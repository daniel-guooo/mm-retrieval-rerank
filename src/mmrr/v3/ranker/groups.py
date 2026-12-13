"""v3-prepare-ranker: candidate groups for training and the fixed validation pool (design doc 8.2).

Training: every protocol-A training prefix whose target the (cross-fitted) pool retrieves becomes a
group of C candidates = target + coarse top ``coarse_top`` + random rest of the pool, kept in pool
order. Fold-k queries use a pool and features built only from users outside fold k.

Validation: the fixed pool with all its candidates (C = pool size), target index -1 when missed.

Stand-in pool until WS5 publishes ``pool_v1``: the frozen V2 three-route RRF Top-400
(``v2_top400``). Training pools are regenerated with the V2 code on fold-k behaviour statistics; the
validation pool is the frozen V2 validation file itself, so the ranker and V2 DIN are compared on
the very same candidates. The coarse order inside a stand-in pool is its RRF order.

Shards: ``groups/shard_<split>[_f<k>]_<i>.npz`` with
query_id, user (str), fold (int8), history (n, history_len) raw ids right-aligned and padded with -1,
candidates (n, C) raw ids (-1 = padding), features (n, C, F) float32, target_index (int16, -1 = miss),
is_last (bool, the user's last prefix), history_len (int16). Feature names live in meta.json.
"""
from __future__ import annotations

import json
import zlib
from concurrent.futures import ProcessPoolExecutor
from pathlib import Path
from time import perf_counter

import numpy as np

from mmrr.artifacts import sha256
from mmrr.v3 import contracts, paths
from mmrr.v3.config import sidecar
from mmrr.v3.ranker import features as F
from mmrr.v3.ranker.settings import V2, Layout, layout

V2_SETTINGS = {"rrf_constant": 60, "weights": {"clip": 1, "covisit": 1, "transition": 2, "two_tower": 1}}
V2_VAL_POOL = Path("seed_outputs/v2_reference/val_frozen_v2/candidates_top400.jsonl")
BATCH = 512


def sample_pick(n_pool: int, target_index: int, size: int, coarse_top: int, rng) -> tuple[np.ndarray, int]:
    """Target + first ``coarse_top`` others + random others; returned in pool order."""
    others = np.delete(np.arange(n_pool), target_index)
    top, rest = others[:coarse_top], others[coarse_top:]
    extra = rng.choice(rest, size=min(size - 1 - len(top), len(rest)), replace=False)
    pick = np.sort(np.concatenate([[target_index], top, extra])).astype(np.int64)
    return pick, int(np.searchsorted(pick, target_index))


def query_rng(seed: int, query_id: str):
    return np.random.default_rng([seed, zlib.crc32(query_id.encode("utf-8"))])


class ShardWriter:
    def __init__(self, directory: Path, prefix: str, size: int):
        self.directory, self.prefix, self.size = directory, prefix, size
        self.buffer: list[dict] = []
        self.files: list[str] = []
        self.count = 0

    def add(self, arrays: dict) -> None:
        self.buffer.append(arrays)
        if sum(len(a["query_id"]) for a in self.buffer) >= self.size:
            self.flush()

    def flush(self) -> None:
        if not self.buffer:
            return
        merged = {key: np.concatenate([a[key] for a in self.buffer]) for key in self.buffer[0]}
        name = f"shard_{self.prefix}_{len(self.files):03d}.npz"
        np.savez(self.directory / name, **merged)
        self.files.append(name)
        self.count += len(merged["query_id"])
        self.buffer = []


def build_arrays(rows, picks, targets, side, behavior, user_model, histories, full_lens, fold, is_last,
                 history_len: int, width: int, lay: Layout = V2, user_state=None) -> dict:
    """Assemble one batch of groups. rows: pool rows; picks: candidate indices per row."""
    B = len(rows)
    candidates = np.full((B, width), -1, dtype=np.int64)
    padded_picks = []
    for b, (row, pick) in enumerate(zip(rows, picks)):
        candidates[b, :len(pick)] = np.asarray(row["candidates"], dtype=np.int64)[pick]
        padded_picks.append(np.concatenate([pick, np.full(width - len(pick), pick[-1] if len(pick) else 0)]))
    hist = F.pack_histories(histories, history_len)
    feats = F.candidate_features(side, behavior, user_model, side.rows(hist), side.rows(candidates),
                                 F.route_block(rows, padded_picks, lay.routes), np.asarray(full_lens), lay,
                                 user_state=user_state)
    feats[candidates < 0] = 0.0
    return {
        "query_id": np.asarray([r["query_id"] for r in rows]),
        "user": np.asarray([str(r["user"]) for r in rows]),
        "fold": np.full(B, fold, dtype=np.int8),
        "history": hist, "candidates": candidates, "features": feats.astype(np.float32),
        "target_index": np.asarray(targets, dtype=np.int16), "is_last": np.asarray(is_last, dtype=bool),
        "history_len": np.asarray([min(len(h), history_len) for h in histories], dtype=np.int16),
    }


def _store():
    from mmrr.v3.items.store import ItemStore

    return ItemStore.published()


def _user_model(cfg, side, fold):
    if cfg["user_model"] == "content":
        return F.ContentUserModel(side)
    from mmrr.v3.ranker.user_signals import WS4UserModel

    return WS4UserModel.load(fold, side.item_ids, cfg["user_model_artifact"])


def train_fold(cfg: dict, fold: int, directory: str, limit: int | None = None) -> dict:
    """Cross-fitted stand-in pool + features for the training queries of one fold."""
    import pandas as pd

    from mmrr.data.loaders import read_interactions
    from mmrr.data.schema import Sequence
    from mmrr.paths import emb_dir
    from mmrr.retrieval_v2 import CandidateSearch
    from mmrr.tower import TowerCatalog

    start = perf_counter()
    queries = contracts.read_queries(paths.queries_dir() / "train.parquet")
    holdout = set(queries.loc[queries["fold"] == fold, "user"])
    observations = dict(read_interactions("microlens", "train"))
    fit = {user: items for user, items in observations.items() if user not in holdout}
    if len(fit) + len(holdout) != len(observations):
        raise ValueError("training users and query users differ")
    mine = queries[queries["fold"] == fold]
    last_end = mine.groupby("user")["prefix_end"].transform("max")
    mine = mine.assign(is_last=mine["prefix_end"] == last_end)
    if limit:
        mine = mine.iloc[:limit]
    search = CandidateSearch(TowerCatalog.load("microlens", emb_dir("microlens")), fit, None, "v2-hybrid",
                             V2_SETTINGS)
    store = _store()
    side = F.ItemSide.from_store(store, fold, cfg["vectors"], cfg["semantic_ids"])
    user_model = _user_model(cfg, side, fold)
    writer = ShardWriter(Path(directory), f"train_f{fold}", cfg["shard_size"])
    k, short = cfg["pool_k"], cfg["pool_history_len"]
    n_queries = n_hits = 0
    records = mine.to_dict("records")
    for lo in range(0, len(records), BATCH):
        chunk = records[lo:lo + BATCH]
        seqs = [Sequence(r["user"], r["history"][-short:], int(r["target"])) for r in chunk]
        pools = list(search.records(seqs, k))
        rows, picks, targets, hists, lens, last = [], [], [], [], [], []
        for query, pool in zip(chunk, pools, strict=True):
            n_queries += 1
            if pool["target_rank"] is None:
                continue
            pick, target = sample_pick(len(pool["candidates"]), pool["target_rank"] - 1,
                                       cfg["candidates_per_group"], cfg["coarse_top"],
                                       query_rng(cfg["seed"], query["query_id"]))
            rows.append({**pool, "query_id": query["query_id"]})
            picks.append(pick)
            targets.append(target)
            hists.append(query["history"])
            lens.append(query["full_history_len"])
            last.append(query["is_last"])
        n_hits += len(rows)
        if rows:
            writer.add(build_arrays(rows, picks, targets, side, search.behavior, user_model, hists, lens, fold,
                                    last, cfg["history_len"], cfg["candidates_per_group"], layout(cfg["pool"])))
        if (lo // BATCH) % 20 == 0:
            print(f"fold {fold}: {lo + len(chunk)}/{len(records)} queries, {n_hits} groups, "
                  f"{perf_counter() - start:.0f}s", flush=True)
    writer.flush()
    return {"split": "train", "fold": fold, "fit_users": len(fit), "holdout_users": len(holdout),
            "queries": n_queries, "groups": n_hits, "hit_rate": n_hits / max(n_queries, 1),
            "files": writer.files, "seconds": perf_counter() - start}


def coarse_pick(n: int, target_index: int, order: np.ndarray, size: int, coarse_top: int, rng):
    """Like ``sample_pick`` but the always-kept head comes from a coarse ``order`` (indices into the pool,
    best first); the result is in pool order."""
    others = order[order != target_index]
    top, rest = others[:coarse_top], others[coarse_top:]
    extra = rng.choice(rest, size=min(size - 1 - len(top), len(rest)), replace=False)
    pick = np.sort(np.concatenate([[target_index], top, extra])).astype(np.int64)
    return pick, int(np.searchsorted(pick, target_index))


def ws5_pool_rrf(cfg) -> dict:
    """The pool's own RRF weighting (from its meta.json), checked against its validation scores."""
    root = ws5_pool_dir(cfg)
    config = json.loads((root / "meta.json").read_text(encoding="utf-8")).get("config") or {}
    spec = {"constant": float(config.get("rrf_constant", 60)), "weights": dict(config.get("rrf_weights") or {})}
    worst = 0.0
    for i, row in enumerate(contracts.read_rows(root / "val" / "candidates.jsonl")):
        if i >= 50:
            break
        calc = F.rrf_scores(row["route_ranks"], len(row["candidates"]), spec)
        worst = max(worst, float(np.max(np.abs(calc - np.asarray(row["scores"], dtype=np.float64)))))
    if worst > 1e-4:
        raise contracts.ContractError(f"{cfg['pool_artifact']}: pool scores are not RRF {spec} of the route ranks "
                                      f"(max diff {worst:.2e}); the serving ranker could not reproduce pool_score")
    return spec


def ws5_pool_dir(cfg) -> Path:
    root = paths.artifact_dir("WS5", cfg["pool_artifact"])
    contracts.verify_published(root)
    return root


def ws5_coarse_scores(cfg, fold: int | None):
    """Prerank scores aligned with the pool candidates (``coarse="prerank"``), else None."""
    if cfg["coarse"] != "prerank":
        return None
    root = paths.artifact_dir("WS5", cfg["prerank_artifact"])
    contracts.verify_published(root)
    meta = json.loads((root / "meta.json").read_text(encoding="utf-8"))
    if meta.get("pool") not in (None, cfg["pool_artifact"]):
        raise contracts.ContractError(f"{cfg['prerank_artifact']} scores pool {meta['pool']}, not {cfg['pool_artifact']}")
    if fold is None:   # val/scores.jsonl: each request's coarse top 200 with scores
        out = {}
        for row in contracts.read_rows(root / "val" / "scores.jsonl"):
            out[str(row["query_id"])] = dict(zip((int(i) for i in row["candidates"]), (float(s) for s in row["scores"])))
        return {"by_query": out}
    with np.load(root / "train" / f"fold{fold}_scores.npz", allow_pickle=False) as data:
        return {k: data[k] for k in data.files}


def prerank_aligned(candidates, scored: dict | None) -> np.ndarray | None:
    """Prerank scores aligned with a pool row (candidates the prerank did not pass on get -inf)."""
    if scored is None:
        return None
    return np.asarray([scored.get(int(i), -np.inf) for i in candidates], dtype=np.float64)


def coarse_order(cfg, n: int, seq_ranks: np.ndarray, pre_scores: np.ndarray | None) -> np.ndarray:
    """Coarse order of a pool of n candidates: prerank score, else seq-route rank (unretrieved last,
    pool order among ties), else pool order."""
    if cfg["coarse"] == "prerank" and pre_scores is not None:
        return np.lexsort((np.arange(n), -pre_scores[:n]))
    if cfg["coarse"] == "seq":
        seq_ranks = np.asarray(seq_ranks[:n], dtype=np.int64)
        ranks = np.where(seq_ranks > 0, seq_ranks, np.iinfo(np.int32).max)
        return np.lexsort((np.arange(n), ranks))
    if cfg["coarse"] not in ("pool", "prerank"):
        raise ValueError(f"unknown coarse order {cfg['coarse']!r}")
    return np.arange(n)


def ws5_train_fold(cfg: dict, fold: int, directory: str | None, limit: int | None = None, *,
                   sink=None, all_candidates: bool = False) -> dict:
    """Groups from WS5's cross-fitted training pool of one fold (only queries whose target is in the pool).

    ``all_candidates``: every pool candidate in pool order (for teacher scores) instead of the coarse
    top + random sample; ``sink(batch)`` receives each batch instead of the shard writer."""
    from mmrr.behavior import BehaviorIndex
    from mmrr.data.loaders import read_interactions

    start = perf_counter()
    root = ws5_pool_dir(cfg)
    pool_meta = json.loads((root / "meta.json").read_text(encoding="utf-8"))
    lay = layout(cfg["pool"])
    route_index = [pool_meta["routes"].index(r) if r in pool_meta["routes"] else None for r in lay.routes]
    with np.load(root / "train" / f"fold{fold}.npz", allow_pickle=False) as data:
        arrays = {k: data[k] for k in data.files}
    pre = ws5_coarse_scores(cfg, fold)
    if pre is not None and not np.array_equal(pre["query_id"], arrays["query_id"]):
        raise contracts.ContractError("prerank scores and pool rows are not aligned")
    queries = contracts.read_queries(paths.queries_dir() / "train.parquet")
    last_end = queries.groupby("user")["prefix_end"].transform("max")
    queries = queries.assign(is_last=queries["prefix_end"] == last_end).set_index("query_id")
    n_total = len(queries[queries["fold"] == fold])
    holdout = set(queries.loc[queries["fold"] == fold, "user"])
    observations = dict(read_interactions("microlens", "train"))
    store = _store()
    behavior = BehaviorIndex((items for user, items in observations.items() if user not in holdout),
                             frozenset(int(i) for i in store.item_ids))
    side = F.ItemSide.from_store(store, fold, cfg["vectors"], cfg["semantic_ids"])
    user_model = _user_model(cfg, side, fold)
    writer = ShardWriter(Path(directory), f"train_f{fold}", cfg["shard_size"]) if sink is None else None
    add = writer.add if sink is None else sink
    n = len(arrays["query_id"]) if not limit else min(limit, len(arrays["query_id"]))
    C = arrays["candidates"].shape[1] if all_candidates else cfg["candidates_per_group"]
    seq = pool_meta["routes"].index("seq") if "seq" in pool_meta["routes"] else None
    for lo in range(0, n, BATCH):
        idx = np.arange(lo, min(lo + BATCH, n))
        qrows = queries.loc[arrays["query_id"][idx]]
        if (qrows["fold"] != fold).any() or (qrows["target"].to_numpy() != arrays["target"][idx]).any():
            raise contracts.ContractError(f"pool fold {fold} rows disagree with the query table")
        picks, targets, sampled = [], [], []
        for i in idx:
            m = int(arrays["n_candidates"][i])
            if all_candidates:
                picks.append(np.concatenate([np.arange(m), np.full(C - m, -1)]))
                targets.append(int(arrays["target_rank"][i]) - 1)
                sampled.append(np.zeros(C, dtype=bool))
                continue
            order = coarse_order(cfg, m, arrays["route_ranks"][i, seq] if seq is not None else np.zeros(m),
                                 None if pre is None else pre["scores"][i])
            target_pos = int(arrays["target_rank"][i]) - 1
            pick, t = coarse_pick(m, target_pos, order, C, cfg["coarse_top"],
                                  query_rng(cfg["seed"], str(arrays["query_id"][i])))
            head = order[order != target_pos][:cfg["coarse_top"]]
            picks.append(np.concatenate([pick, np.full(C - len(pick), -1)]))
            targets.append(t)
            sampled.append(np.concatenate([~np.isin(pick, head) & (pick != target_pos),
                                           np.zeros(C - len(pick), dtype=bool)]))
        picks = np.stack(picks)
        safe = np.maximum(picks, 0)
        rows_i = idx[:, None]
        cands = np.where(picks >= 0, arrays["candidates"][rows_i, safe], -1).astype(np.int64)
        R = len(lay.routes)
        ranks = np.zeros((len(idx), R, C), dtype=np.float32)
        rscores = np.zeros((len(idx), R, C), dtype=np.float32)
        for r, src in enumerate(route_index):
            if src is not None:
                ranks[:, r] = arrays["route_ranks"][rows_i, src, safe]
                rscores[:, r] = np.nan_to_num(arrays["route_scores"][rows_i, src, safe].astype(np.float32))
        ranks[np.broadcast_to((picks < 0)[:, None, :], ranks.shape)] = 0
        block = F.route_columns(arrays["scores"][rows_i, safe], ranks, rscores, safe.astype(np.float32))
        hists = [list(h) for h in qrows["history"]]
        hist = F.pack_histories(hists, cfg["history_len"])
        feats = F.candidate_features(side, behavior, user_model, side.rows(hist), side.rows(cands), block,
                                     qrows["full_history_len"].to_numpy(), lay)
        feats[cands < 0] = 0.0
        add({"query_id": arrays["query_id"][idx].astype(str), "user": arrays["user"][idx].astype(str),
                    "fold": np.full(len(idx), fold, dtype=np.int8), "history": hist, "candidates": cands,
                    "features": feats.astype(np.float32), "target_index": np.asarray(targets, dtype=np.int16),
                    "is_last": qrows["is_last"].to_numpy(dtype=bool), "sampled": np.stack(sampled),
                    "history_len": np.asarray([min(len(h), cfg["history_len"]) for h in hists], dtype=np.int16)})
        if (lo // BATCH) % 20 == 0:
            print(f"ws5 fold {fold}: {lo + len(idx)}/{n} groups, {perf_counter() - start:.0f}s", flush=True)
    if writer is not None:
        writer.flush()
    return {"split": "train", "fold": fold, "holdout_users": len(holdout), "queries": n_total, "groups": n,
            "hit_rate": n / max(n_total, 1), "files": writer.files if writer else [], "seconds": perf_counter() - start,
            "pool_manifest_sha256": sha256(root / "MANIFEST.json")}


def ws5_val_pool(cfg: dict, directory: str, limit: int | None = None) -> dict:
    """Features for WS5's validation pool, all candidates (or the coarse top ``val_keep``)."""
    from mmrr.behavior import BehaviorIndex
    from mmrr.data.loaders import read_interactions

    start = perf_counter()
    root = ws5_pool_dir(cfg)
    rows = list(contracts.read_rows(root / "val" / "candidates.jsonl"))[:limit or None]
    queries = contracts.read_queries(paths.queries_dir() / "val.parquet").set_index("query_id")
    store = _store()
    lay = layout(cfg["pool"])
    side = F.ItemSide.from_store(store, None, cfg["vectors"], cfg["semantic_ids"])
    behavior = BehaviorIndex((items for _, items in read_interactions("microlens", "train")),
                             frozenset(int(i) for i in store.item_ids))
    user_model = _user_model(cfg, side, None)
    width = max(len(r["candidates"]) for r in rows)
    writer = ShardWriter(Path(directory), "val", cfg["shard_size"])
    hits = 0
    for lo in range(0, len(rows), BATCH):
        chunk = rows[lo:lo + BATCH]
        batch, picks, targets, hists, lens = [], [], [], [], []
        for row in chunk:
            query = queries.loc[row["query_id"]]
            if int(query["target"]) != int(row["target"]):
                raise contracts.ContractError(f"validation pool and queries disagree for {row['query_id']}")
            batch.append(row)
            picks.append(np.arange(len(row["candidates"])))
            targets.append(-1 if row.get("target_rank") is None else row["target_rank"] - 1)
            hists.append(list(query["history"]))
            lens.append(int(query["full_history_len"]))
        hits += sum(t >= 0 for t in targets)
        writer.add(build_arrays(batch, picks, targets, side, behavior, user_model, hists, lens, -1,
                                [True] * len(batch), cfg["history_len"], width, lay))
    writer.flush()
    return {"split": "val", "fold": None, "queries": len(rows), "groups": len(rows), "hits": hits,
            "files": writer.files, "pool_manifest_sha256": sha256(root / "MANIFEST.json"),
            "seconds": perf_counter() - start}


def v2_val_rows(shared: Path) -> list[dict]:
    path = shared / V2_VAL_POOL
    return list(contracts.read_rows(path))


def val_pool(cfg: dict, directory: str, limit: int | None = None) -> dict:
    """Features for the fixed validation pool (all candidates, full-data statistics)."""
    from mmrr.behavior import BehaviorIndex
    from mmrr.data.loaders import read_interactions

    start = perf_counter()
    shared = paths.shared_root()
    queries = contracts.read_queries(paths.queries_dir() / "val.parquet").set_index("user")
    rows = v2_val_rows(shared)
    if limit:
        rows = rows[:limit]
    store = _store()
    side = F.ItemSide.from_store(store, None, cfg["vectors"], cfg["semantic_ids"])
    behavior = BehaviorIndex((items for _, items in read_interactions("microlens", "train")),
                             frozenset(int(i) for i in store.item_ids))
    user_model = _user_model(cfg, side, None)
    writer = ShardWriter(Path(directory), "val", cfg["shard_size"])
    hits = 0
    for lo in range(0, len(rows), BATCH):
        chunk = rows[lo:lo + BATCH]
        batch, picks, targets, hists, lens = [], [], [], [], []
        for row in chunk:
            query = queries.loc[str(row["user"])]
            if int(query["target"]) != int(row["target"]) or list(query["history"])[-len(row["history"]):] != row["history"]:
                raise ValueError(f"validation pool and queries disagree for user {row['user']}")
            batch.append({**row, "query_id": query["query_id"]})
            picks.append(np.arange(len(row["candidates"])))
            targets.append(-1 if row["target_rank"] is None else row["target_rank"] - 1)
            hists.append(list(query["history"]))
            lens.append(int(query["full_history_len"]))
        hits += sum(t >= 0 for t in targets)
        writer.add(build_arrays(batch, picks, targets, side, behavior, user_model, hists, lens, -1,
                                [True] * len(batch), cfg["history_len"], cfg["pool_k"], layout(cfg["pool"])))
    writer.flush()
    return {"split": "val", "fold": None, "queries": len(rows), "groups": len(rows), "hits": hits,
            "files": writer.files, "pool_sha256": sha256(shared / V2_VAL_POOL), "seconds": perf_counter() - start}


def _run(job):
    kind, cfg, fold, directory, limit = job
    import torch

    torch.set_num_threads(1)
    if cfg["pool"] == "ws5":
        return ws5_train_fold(cfg, fold, directory, limit) if kind == "train" else ws5_val_pool(cfg, directory, limit)
    return train_fold(cfg, fold, directory, limit) if kind == "train" else val_pool(cfg, directory, limit)


def prepare(cfg: dict, output: Path, *, folds=range(5), workers: int = 4, limit: int | None = None,
            include_val: bool = True) -> dict:
    """Write ``output/groups/`` (shards + meta.json). Restartable per job: finished jobs are skipped."""
    groups = output / "groups"
    groups.mkdir(parents=True, exist_ok=True)
    done_dir = groups / ".done"
    done_dir.mkdir(exist_ok=True)
    jobs = [("train", cfg, k, str(groups), limit) for k in folds]
    if include_val:
        jobs.append(("val", cfg, None, str(groups), limit))
    pending = [j for j in jobs if not (done_dir / f"{j[0]}_{j[2]}.json").exists()]
    for job in pending:  # clear partial shards of unfinished jobs
        prefix = "val" if job[0] == "val" else f"train_f{job[2]}"
        for stale in groups.glob(f"shard_{prefix}_*.npz"):
            stale.unlink()
    import multiprocessing as mp

    with ProcessPoolExecutor(max_workers=max(1, min(workers, len(pending) or 1)),
                             mp_context=mp.get_context("spawn")) as pool:
        for job, stats in zip(pending, pool.map(_run, pending)):
            (done_dir / f"{job[0]}_{job[2]}.json").write_text(json.dumps(stats), encoding="utf-8")
            print(json.dumps({k: v for k, v in stats.items() if k != "files"}), flush=True)
    jobs_stats = [json.loads((done_dir / f"{j[0]}_{j[2]}.json").read_text()) for j in jobs]
    files = sorted(p.name for p in groups.glob("shard_*.npz"))
    store = _store()
    lay = layout(cfg["pool"])
    meta = {**contracts.provenance(), **sidecar(cfg), "features": list(lay.features), "groups": lay.groups,
            "routes": list(lay.routes),
            "pool": cfg["pool"], "user_model": cfg["user_model"], "history_len": cfg["history_len"],
            "candidates_per_group": cfg["candidates_per_group"], "limit": limit,
            "pool_rrf": ws5_pool_rrf(cfg) if cfg["pool"] == "ws5" else None,
            "jobs": jobs_stats, "files": {name: sha256(groups / name) for name in files},
            "inputs": {"queries_meta.json": sha256(paths.queries_dir() / "meta.json"),
                       "item_ids_sha256": _item_ids_hash(store),
                       **{f"ws3/{name}": sha256(store.layout.root / name / "MANIFEST.json")
                          for name in ("vectors_aligned", "semantic_ids", "item_table", "hashtags")}}}
    contracts.save_json(groups / "meta.json", meta)
    return meta


def _item_ids_hash(store) -> str:
    import hashlib

    return hashlib.sha256(np.ascontiguousarray(store.item_ids, dtype=np.int64).tobytes()).hexdigest()


def load_groups(directory: Path, split: str, *, folds=None, verify: bool = True,
                lay: Layout | None = None, feature_dtype=np.float32) -> tuple[dict, dict]:
    """Concatenate the shards of one split (``train`` or ``val``) into memory, in ``lay`` feature order
    (default: the layout of the pool the groups were built from). Arrays are preallocated and filled
    shard by shard, so peak memory stays near the final size; ``feature_dtype=np.float16`` halves the
    feature block for training."""
    meta = json.loads((directory / "meta.json").read_text(encoding="utf-8"))
    if lay is None:
        lay = layout(meta.get("routes") or meta.get("pool") or "v2_top400")
    FEATURES = list(lay.features)
    stored = list(meta["features"])
    meta["dropped_features"] = sorted(set(stored) - set(FEATURES))
    meta["missing_features"] = [name for name in FEATURES if name not in stored]
    names = sorted(n for n in meta["files"] if n.startswith(f"shard_{split}"))
    if folds is not None and split == "train":
        names = [n for n in names if int(n.split("_f")[1].split("_")[0]) in set(folds)]
    if not names:
        raise FileNotFoundError(f"no {split} shards in {directory}")
    sizes, spec = [], {}
    for name in names:
        if verify and sha256(directory / name) != meta["files"][name]:
            raise contracts.ContractError(f"{directory}/{name}: checksum mismatch")
        with np.load(directory / name, allow_pickle=False) as data:
            sizes.append(len(data["query_id"]))
            if not spec:
                for key in data.files:
                    arr = data[key]
                    spec[key] = (arr.shape[1:], arr.dtype)
    total, column = sum(sizes), {name: stored.index(name) for name in FEATURES if name in stored}
    out = {}
    for key, (shape, dtype) in spec.items():
        if key == "features":
            out[key] = np.zeros((total, shape[0], len(FEATURES)), dtype=feature_dtype)
        else:
            out[key] = np.empty((total, *shape), dtype=dtype)
    lo = 0
    for name, n in zip(names, sizes):
        with np.load(directory / name, allow_pickle=False) as data:
            for key in spec:
                arr = data[key]
                if key != "features":
                    out[key][lo:lo + n] = arr
                elif stored == FEATURES:
                    out[key][lo:lo + n] = arr
                else:  # older shards: reorder by name, absent features stay zero
                    for i, name_ in enumerate(FEATURES):
                        if name_ in column:
                            out[key][lo:lo + n, :, i] = arr[..., column[name_]]
        lo += n
    data = out
    meta["features"], meta["groups"], meta["routes"] = FEATURES, lay.groups, list(lay.routes)
    return meta, data
