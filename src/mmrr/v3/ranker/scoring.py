"""Scoring with a trained WS6 ranker: the Scorer interface, validation export, metrics against
V2 DIN on the same pool, top-10 hit decomposition and CPU latency (design doc 8.4)."""
from __future__ import annotations

import functools
import json
import math
from collections import Counter
from pathlib import Path
from time import perf_counter
from types import SimpleNamespace

import numpy as np
import torch

from mmrr.v3 import contracts, paths
from mmrr.v3.eval import metrics
from mmrr.v3.ranker import features as F
from mmrr.v3.ranker.groups import V2_VAL_POOL, build_arrays
from mmrr.v3.ranker.settings import from_checkpoint, layout, select
from mmrr.v3.ranker.train import Tensors, load_checkpoint, predict, ranks_with_ties, to_rows

POOL_BUCKETS = ((1, 10), (11, 50), (51, 100), (101, 200), (201, 400), (401, None))


class RankerScorer:
    """Scorer (design doc 4.3): ``score(state, pools)`` -> one score array per pool, in pool order.

    A pool is any object with ``items`` and optional ``scores``, ``route_scores``, ``route_ranks``
    (the CandidatePool fields), or a candidate-row dict. Features use the full-data item tables,
    behaviour statistics and user model. CPU only.
    """

    def __init__(self, checkpoint: Path, *, store=None, behavior=None, user_model=None, reuse_state: bool = True):
        from mmrr.behavior import BehaviorIndex
        from mmrr.data.loaders import read_interactions
        from mmrr.v3.items.store import ItemStore

        self.model, blob = load_checkpoint(Path(checkpoint))
        self.config = blob["config"]
        self.model_layout = from_checkpoint(blob)
        self.layout = layout(self.model_layout.routes)  # features are computed in the code's layout ...
        store = store or ItemStore.published()
        if not np.array_equal(store.item_ids, blob["item_ids"].numpy()):
            raise contracts.ContractError("ranker checkpoint and item store use different item ids")
        self.side = F.ItemSide.from_store(store, None, self.config["vectors"], self.config["semantic_ids"])
        self.behavior = behavior or BehaviorIndex((items for _, items in read_interactions("microlens", "train")),
                                                  frozenset(int(i) for i in store.item_ids))
        if user_model is None:
            from mmrr.v3.ranker.groups import _user_model

            user_model = _user_model(self.config, self.side, None)
        self.user_model = user_model
        self.reuse_state = reuse_state   # only when the caller's state comes from the ranker's own user model
        # WS5-pool models: pool_score is recomputed from route ranks with the training pool's RRF weights
        self.pool_rrf = None
        if self.config.get("pool") == "ws5":
            self.pool_rrf = blob.get("pool_rrf") or F.DEFAULT_POOL_RRF

    def _row(self, history, pool) -> dict:
        if isinstance(pool, dict):
            row = {**pool, "history": list(history)}
        else:
            items = list(pool.items)
            row = {"query_id": "", "user": "", "history": list(history), "candidates": items,
                   "scores": list(getattr(pool, "scores", None) or [0.0] * len(items)),
                   "route_scores": getattr(pool, "route_scores", None) or {},
                   "route_ranks": getattr(pool, "route_ranks", None) or {}}
        if self.pool_rrf is not None:
            row["scores"] = F.rrf_scores(row["route_ranks"], len(row["candidates"]), self.pool_rrf).tolist()
        return row

    def _state_slice(self, state, index):
        """The caller's user-model state for some requests, when it can stand in for re-encoding here."""
        if (state is None or not self.reuse_state or self.config.get("user_model") != "ws4"
                or not hasattr(state, "short")):
            return None
        return SimpleNamespace(short=np.asarray(state.short)[index], interests=np.asarray(state.interests)[index],
                               histories=[state.histories[i] for i in index])

    @torch.inference_mode()
    def score_rows(self, rows: list[dict], state=None) -> list[np.ndarray]:
        """Scores per candidate row; ``state``: the WS4 UserState of these rows (skips re-encoding)."""
        out = [None] * len(rows)
        by_width: dict[int, list[int]] = {}
        for i, row in enumerate(rows):
            by_width.setdefault(len(row["candidates"]), []).append(i)
        for width, index in by_width.items():
            if width == 0:
                for i in index:
                    out[i] = np.zeros(0, dtype=np.float32)
                continue
            batch = [{**rows[i], "query_id": rows[i].get("query_id", ""), "user": rows[i].get("user", "")}
                     for i in index]
            arrays = build_arrays(batch, [np.arange(width)] * len(batch), [-1] * len(batch), self.side,
                                  self.behavior, self.user_model, [r["history"] for r in batch],
                                  [len(r["history"]) for r in batch], -1, [True] * len(batch),
                                  self.config["history_len"], width, self.layout,
                                  user_state=self._state_slice(state, index))
            feats = select(arrays["features"], self.layout, self.model_layout)  # ... and fed in the model's order
            logits = self.model(torch.from_numpy(to_rows(self.side.item_ids, arrays["history"])),
                                torch.from_numpy(to_rows(self.side.item_ids, arrays["candidates"])),
                                torch.from_numpy(feats), torch.zeros(len(batch), dtype=torch.long))
            for i, scores in zip(index, logits.numpy()):
                out[i] = scores
        return out

    def score(self, state, pools) -> list[np.ndarray]:
        return self.score_rows([self._row(h, p) for h, p in zip(state.histories, pools, strict=True)], state)


def v2_din_ranks() -> dict:
    """Frozen V2 validation ranks (three-route Top-400 + DIN), keyed by user."""
    return metrics.v2_reference_ranks("val")


def decomposition(rows: list[dict], ours: dict, v2: dict, routes=layout("v2_top400").routes) -> dict:
    """Top-10 hits new / kept / dropped vs V2 DIN, by target's original routes and pool-rank bucket."""
    table: dict = {"by_routes": {}, "by_route": {}, "by_pool_rank": {}}
    totals = Counter()
    for row in rows:
        pool_rank = row["target_rank"]
        if pool_rank is None:
            continue
        a = v2[str(row["user"])]
        b = ours[str(row["user"])]
        a_hit, b_hit = a is not None and a <= 10, b is not None and b <= 10
        kind = "kept" if a_hit and b_hit else "new" if b_hit else "dropped" if a_hit else None
        hit = [r for r in routes if (row["route_ranks"].get(r) or [None] * pool_rank)[pool_rank - 1] not in (None, 0)]
        hit_routes = "+".join(hit) or "rrf_only"
        bucket = next((f"{lo}-{hi}" if hi else f">{lo - 1}") for lo, hi in POOL_BUCKETS
                      if lo <= pool_rank and (hi is None or pool_rank <= hi))
        cells = [("by_routes", hit_routes), ("by_pool_rank", bucket)] + [("by_route", r) for r in hit]
        for key, value in cells:   # by_route: a target counts once for every route that retrieved it
            cell = table[key].setdefault(value, Counter())
            cell["targets"] += 1
            if kind:
                cell[kind] += 1
        if kind:
            totals[kind] += 1
        totals["targets"] += 1
    return {"totals": dict(totals), **{k: {g: dict(c) for g, c in sorted(v.items())} for k, v in table.items()}}


def validation_rows(cfg: dict) -> list[dict]:
    if cfg["pool"] == "ws5":
        from mmrr.v3.ranker.groups import ws5_pool_dir

        return list(contracts.read_rows(ws5_pool_dir(cfg) / "val" / "candidates.jsonl"))
    return list(contracts.read_rows(paths.shared_root() / V2_VAL_POOL))


def coarse_view(cfg: dict, name: str) -> dict:
    """Config of one coarse view: ``seq``, ``pool``, ``prerank`` (the model's own ``prerank_artifact``) or the
    name of another published WS5 prerank artifact (e.g. ``prerank_v2_s2025``)."""
    if name in ("seq", "pool", "prerank"):
        return {**cfg, "coarse": name}
    if not (paths.artifact_dir("WS5", name) / "MANIFEST.json").is_file():
        raise contracts.ContractError(f"unknown coarse view {name!r}: not seq/pool/prerank nor a published WS5 artifact")
    return {**cfg, "coarse": "prerank", "prerank_artifact": name}


def coarse_keep(cfg: dict, rows: list[dict], width: int, keep: int, *, with_rank: bool = False):
    """(n, width) mask of the candidates the coarse stage would pass on (top ``keep``); with ``with_rank``
    also their 1-based coarse positions (0 = not passed on)."""
    from mmrr.v3.ranker.groups import coarse_order, prerank_aligned, ws5_coarse_scores

    pre = ws5_coarse_scores(cfg, None)
    mask = np.zeros((len(rows), width), dtype=bool)
    position = np.zeros((len(rows), width), dtype=np.int32)
    for b, row in enumerate(rows):
        n = len(row["candidates"])
        seq = np.array([0 if r is None else r for r in (row.get("route_ranks") or {}).get("seq") or [0] * n])
        scores = None if pre is None else prerank_aligned(row["candidates"], pre["by_query"].get(str(row["query_id"])))
        if pre is not None and scores is None:
            raise contracts.ContractError(f"no prerank scores for {row['query_id']}")
        order = coarse_order(cfg, n, seq, scores)
        if scores is not None:
            order = order[np.isfinite(scores[order])]
        mask[b, order[:keep]] = True
        position[b, order[:keep]] = np.arange(1, len(order[:keep]) + 1)
    return (mask, position) if with_rank else mask


def summarise_ranks(data, ranks, retrieval, by_user, routes, v2) -> dict:
    summary = metrics.summarize(ranks, retrieval)
    hit_ranks = [r for r, rr in zip(ranks, retrieval) if rr is not None]
    summary.update({"cond_HR@10": metrics.hr(hit_ranks, 10), "cond_NDCG@10": metrics.ndcg(hit_ranks, 10),
                    "n_queries": len(ranks), "n_pool_hits": len(hit_ranks)})
    ours = {str(u): r for u, r in zip(data["user"], ranks)}
    v2_hits = [v2[str(u)] for u, rr in zip(data["user"], retrieval) if rr is not None]
    return {"metrics": summary,
            "v2_frozen": {"HR@10": metrics.hr(list(v2.values()), 10), "NDCG@10": metrics.ndcg(list(v2.values()), 10),
                          "cond_HR@10_same_targets": metrics.hr(v2_hits, 10)},
            "paired_vs_v2": {m: metrics.paired_bootstrap(v2, ours, m) for m in ("HR@10", "NDCG@10", "HR@3")},
            "decomposition": decomposition(list(by_user.values()), ours, v2, routes)}


FREQ_BUCKETS = ((0, 0), (1, 10), (11, 100), (101, None))   # training frequency of the target


@functools.lru_cache(maxsize=1)
def _slate_items():
    from mmrr.v3.slate.items import SlateItems

    return SlateItems.published()


def exposure_report(data: dict, logits: np.ndarray, ranks: list, targets: list[int], items=None) -> dict:
    """Beyond-accuracy view of the top-10 lists (WS7's definitions, mmrr.v3.slate.metrics): coverage@10,
    low-frequency share, novelty, exposure Gini, and HR@10 by the target's training frequency."""
    from mmrr.v3.slate.metrics import list_stats

    items = items or _slate_items()
    order = np.argsort(-logits, axis=1, kind="stable")[:, :10]
    lists = []
    for b in range(len(logits)):
        keep = order[b][np.isfinite(logits[b][order[b]]) & (data["candidates"][b][order[b]] >= 0)]
        lists.append([int(i) for i in data["candidates"][b][keep]])
    stats = list_stats(items, lists, 10, lowfreq=10)
    freq = items.freq(items.rows(list(targets)))
    by_freq = {}
    for lo, hi in FREQ_BUCKETS:
        sel = [r for r, f in zip(ranks, freq) if f >= lo and (hi is None or f <= hi)]
        name = f"{lo}" if hi == lo else (f"{lo}-{hi}" if hi is not None else f">{lo - 1}")
        by_freq[name] = {"n": len(sel), "HR@10": metrics.hr(sel, 10) if sel else None}
    low = [r for r, f in zip(ranks, freq) if f <= 10]
    return {**{k: stats[k] for k in ("coverage@10", "lowfreq_share@10", "novelty@10", "exposure_gini@10",
                                     "ILD@10")},
            "lowfreq_HR@10": metrics.hr(low, 10) if low else None, "HR@10_by_target_train_freq": by_freq}


def prerank_published(cfg: dict) -> bool:
    return (paths.artifact_dir("WS5", cfg.get("prerank_artifact", "prerank_v1")) / "MANIFEST.json").is_file()


def export_validation(model_path: Path, groups_dir: Path, output: Path, *, benchmark: int = 200,
                      threads: int = 4, keep: int | None = None, coarse: list[str] | None = None,
                      log=print) -> dict:
    """Score the fixed validation pool from prepared groups; write scores.jsonl, ranks.jsonl, metrics.json.

    V2 pool: the ranker scores all 400 candidates, compared with V2 DIN on the same pool.
    WS5 pool: also reported on the coarse top ``keep`` of each order in ``coarse`` (default: WS5 prerank
    when published, then the seq-route order), which is what the ranker sees in the V3 chain; the first
    of them is the headline view written to scores.jsonl / ranks.jsonl."""
    from mmrr.v3.ranker.groups import load_groups

    torch.set_num_threads(threads)
    model, blob = load_checkpoint(model_path)
    cfg = blob["config"]
    lay = from_checkpoint(blob)
    meta, data = load_groups(groups_dir, "val", lay=lay)
    val = Tensors(data, blob["item_ids"].numpy(), None, 1.0, table=0)
    logits = predict(model, val)
    target = data["target_index"].astype(np.int64)
    pool_rows = validation_rows(cfg)
    by_user = {str(r["user"]): r for r in pool_rows}
    rows = [by_user[str(u)] for u in data["user"]]
    v2 = v2_din_ranks()
    retrieval_full = [None if t < 0 else int(t) + 1 for t in target]
    targets_raw = [int(r["target"]) for r in rows]
    full_ranks = ranks_with_ties(logits, data["candidates"], target)
    report = {"pool": cfg["pool"], "full_pool": summarise_ranks(
        data, full_ranks, retrieval_full, by_user, lay.routes, v2)}
    report["full_pool"]["exposure"] = exposure_report(data, logits, full_ranks, targets_raw)
    view, retrieval = "full_pool", retrieval_full
    if keep and cfg["pool"] == "ws5":
        # coarse views: what the ranker sees in the V3 chain. The first listed is the headline view
        # (WS5 prerank when published, else the seq-route order) and is the one written to scores.jsonl.
        views = list(coarse or ([c for c in ("prerank", "seq") if c != "prerank" or prerank_published(cfg)]))
        full_logits, full_target = logits, target
        for name in views[::-1]:
            mask, position = coarse_keep(coarse_view(cfg, name), rows, full_logits.shape[1], keep, with_rank=True)
            logits = np.where(mask, full_logits, -np.inf)
            target = np.where((full_target >= 0) & mask[np.arange(len(full_target)), np.maximum(full_target, 0)],
                              full_target, -1)
            # retrieval rank in a coarse view = the target's coarse position (Recall@k = coarse recall)
            retrieval = [None if t < 0 else int(position[b, t]) for b, t in enumerate(target)]
            view = f"{name}_top{keep}"
            view_ranks = ranks_with_ties(logits, data["candidates"], target)
            report[view] = summarise_ranks(data, view_ranks, retrieval, by_user, lay.routes, v2)
            report[view]["exposure"] = exposure_report(data, logits, view_ranks, targets_raw)
    ranks = ranks_with_ties(logits, data["candidates"], target)
    output.mkdir(parents=True, exist_ok=True)

    def score_rows():
        for b, qid in enumerate(data["query_id"]):
            valid = (data["candidates"][b] >= 0) & np.isfinite(logits[b])
            yield {"query_id": str(qid), "user": str(data["user"][b]), "target": int(rows[b]["target"]),
                   "candidates": [int(i) for i in data["candidates"][b][valid]],
                   "scores": [round(float(s), 6) for s in logits[b][valid]],
                   "pool_version": cfg["pool"] if cfg["pool"] != "ws5" else cfg["pool_artifact"],
                   "target_rank": ranks[b]}

    contracts.write_rows(output / "scores.jsonl", score_rows(), contracts.validate_score_row)
    rank_rows = [{"query_id": str(q), "user": str(u), "target": int(r["target"]), "rank": k, "retrieval_rank": rr}
                 for q, u, r, k, rr in zip(data["query_id"], data["user"], rows, ranks, retrieval)]
    contracts.write_rows(output / "ranks.jsonl", rank_rows, contracts.validate_rank_row)
    report.update({"view": view, **report[view],
                   "groups_meta_sha256": contracts.sha256(groups_dir / "meta.json"),
                   "model_sha256": contracts.sha256(model_path)})
    if benchmark:
        report["latency"] = benchmark_latency(model_path, pool_rows, benchmark, log=log)
    contracts.save_json(output / "metrics.json", report)
    return report


def benchmark_latency(model_path: Path, pool_rows: list[dict], n: int, *, candidates: int = 200,
                      warmup: int = 10, log=print) -> dict:
    """Single-thread CPU latency per request with ``candidates`` candidates (features + model)."""
    from mmrr.v3.ranker.groups import load_groups  # noqa: F401  (keeps import order stable)

    previous = torch.get_num_threads()
    torch.set_num_threads(1)
    try:
        from threadpoolctl import threadpool_limits   # numpy BLAS to one thread as well
    except ImportError:  # pragma: no cover
        threadpool_limits = None
    limits = threadpool_limits(1) if threadpool_limits else None
    try:
        scorer = RankerScorer(model_path)
        queries = contracts.read_queries(paths.queries_dir() / "val.parquet").set_index("user")
        sample = np.linspace(0, len(pool_rows) - 1, min(n + warmup, len(pool_rows)), dtype=int)
        rows = []
        for i in sample:
            row = dict(pool_rows[i])
            row["history"] = list(queries.loc[str(row["user"])]["history"])
            for key in ("candidates", "scores"):
                row[key] = row[key][:candidates]
            for key in ("route_ranks", "route_scores"):
                row[key] = {r: v[:candidates] for r, v in row[key].items()}
            rows.append(row)
        reuse = scorer.config.get("user_model") == "ws4"
        total, encode = [], []
        for row in rows:
            state = None
            if reuse:   # serving encodes the user once per request before retrieval and passes it on
                start = perf_counter()
                rows_ = scorer.side.rows(F.pack_histories([row["history"]], scorer.config["history_len"]))
                state = scorer.user_model.model.encode(scorer.user_model.histories(rows_))
                encode.append(perf_counter() - start)
            start = perf_counter()
            scorer.score_rows([row], state)
            total.append(perf_counter() - start)

        def pct(values, q):
            return float(np.percentile(np.asarray(values[warmup:]) * 1000, q))
        out = {"candidates": candidates, "n_requests": len(rows) - warmup, "threads": 1,
               "p50_ms": pct(total, 50), "p95_ms": pct(total, 95),
               "user_state": "reused from serving" if reuse else "computed by the ranker"}
        if encode:
            out.update(encode_p50_ms=pct(encode, 50), encode_p95_ms=pct(encode, 95))
        log(json.dumps({"latency": out}))
        return out
    finally:
        torch.set_num_threads(previous)
        if limits is not None:
            limits.unregister()


def run_record(run_id: str, report: dict, cfg: dict, artifact_dir: str, seed: int) -> dict:
    m = report["metrics"]
    return {"run_id": run_id, "workstream": "WS6", "split": "val", "protocol": "A",
            "history_len": cfg["model"]["history_cap"], "seed": seed,
            "metrics": {"HR@10": m["HR@10"], "NDCG@10": m["NDCG@10"], "MRR": m["MRR"], "HR@3": m["HR@3"],
                        "Recall@400": m.get("Recall@400"), "cond_HR@10": m["cond_HR@10"],
                        "p95_ms": (report.get("latency") or {}).get("p95_ms"),
                        **{k: (report.get("exposure") or {}).get(k) for k in ("coverage@10", "ILD@10", "lowfreq_HR@10")}},
            "config_sha256": report.get("config_sha256") or "", "artifact_dir": artifact_dir,
            "pool": cfg["pool"], "user_model": cfg["user_model"],
            "paired_vs_v2": {k: {f: v[f] for f in ("diff", "ci_low", "ci_high")}
                             for k, v in report["paired_vs_v2"].items()}}


def factory(spec: dict, context=None) -> RankerScorer:
    """WS7 serve hook (docs/v3_serving.md): ``"ranker": {"factory": "mmrr.v3.ranker.scoring:factory",
    "path": "shared:artifacts/ws6/<name>"}``. Reuses the serving context's item store when present."""
    from mmrr.v3.serve import resolve

    root = resolve(spec["path"])
    if (root / "MANIFEST.json").is_file():
        contracts.verify_published(root)
    store = getattr(context, "extra", {}).get("item_store") if context is not None else None
    model_path = root / "model.pt"
    serving_model = getattr(context, "user_model", None)
    blob_cfg = torch.load(model_path, map_location="cpu", weights_only=False)["config"]
    if blob_cfg.get("user_model") == "ws4" and serving_model is not None and same_user_model(serving_model, blob_cfg):
        # the serving WS4 model is the one the ranker was trained with: share it and its per-request state
        from mmrr.v3.ranker.user_signals import WS4UserModel

        return RankerScorer(model_path, store=store,
                            user_model=WS4UserModel(serving_model, np.asarray(serving_model.item_ids)))
    return RankerScorer(model_path, store=store, reuse_state=False)


def same_user_model(model, cfg: dict) -> bool:
    """Whether a loaded WS4 UserModel is the full model of the ranker's ``user_model_artifact``."""
    from mmrr.v3.ranker.user_signals import artifact_root
    from mmrr.v3.user_model.api import _fold_dir

    try:
        expected = _fold_dir(artifact_root(cfg.get("user_model_artifact")), None)
        return getattr(model, "fold", None) is None and Path(model.directory).resolve() == expected.resolve()
    except Exception:  # noqa: BLE001 - unknown model: do not share
        return False


def publish_run(run_dir: Path, name: str, note: str = "") -> Path:
    """Copy the serving checkpoint, config, validation scores and metrics to artifacts/ws6/<name>/."""
    import shutil
    import tempfile

    from mmrr.v3.ranker.train import load_checkpoint

    _, blob = load_checkpoint(run_dir / "best.pt")
    with tempfile.TemporaryDirectory() as tmp:
        stage = Path(tmp) / name
        stage.mkdir()
        shutil.copy2(run_dir / "best.pt", stage / "model.pt")
        for file in ("scores.jsonl", "ranks.jsonl", "metrics.json", "train_log.json"):
            if (run_dir / file).is_file():
                shutil.copy2(run_dir / file, stage / file)
        if (run_dir / "teacher").is_dir():   # pool-aligned teacher scores for WS5 distillation
            shutil.copytree(run_dir / "teacher", stage / "teacher")
        from mmrr.v3.config import config_hash

        contracts.save_json(stage / "config.json", blob["config"])
        contracts.save_json(stage / "meta.json", {
            **contracts.provenance(), "name": name, "config_sha256": config_hash(blob["config"]),
            "features": blob["features"], "split": "val", "fold": None, "n_items": int(len(blob["item_ids"])),
            "pool": blob["config"]["pool"], "user_model": blob["config"]["user_model"],
            "files": {p.name: contracts.sha256(p) for p in sorted(stage.iterdir()) if p.is_file()}})
        return contracts.publish(stage, "WS6", name, note)


# ---------------------------------------------------------------------------------------------
# Teacher scores for WS5's prerank distillation: every pool candidate, aligned with pool rows.

def teacher_scores_val(model_path: Path, groups_dir: Path, output: Path, *, threads: int = 4) -> Path:
    """``val/scores.npz``: query_id (n,), candidates (n, W) int64 (-1 pad), scores (n, W) float32 (-inf pad),
    rows and columns in the order of WS5's val/candidates.jsonl (the val groups keep all candidates)."""
    from mmrr.v3.ranker.groups import load_groups

    torch.set_num_threads(threads)
    model, blob = load_checkpoint(model_path)
    _, data = load_groups(groups_dir, "val", lay=from_checkpoint(blob))
    val = Tensors(data, blob["item_ids"].numpy(), None, 1.0, table=0)
    logits = predict(model, val).astype(np.float32)
    path = output / "val" / "scores.npz"
    path.parent.mkdir(parents=True, exist_ok=True)
    np.savez(path, query_id=np.asarray(data["query_id"]).astype(str), candidates=data["candidates"],
             scores=logits)
    return path


def teacher_scores_train(model_path: Path, fold: int, output: Path, *, threads: int = 4, store=None,
                         limit: int | None = None, log=print) -> Path:
    """``train/fold{k}_scores.npz`` aligned with WS5 pool_v1 ``train/fold{k}.npz`` (rows and candidate
    columns): query_id (n,), scores (n, W) float32 (-inf on padding). Features use fold-k behaviour,
    vectors and user model, and the model reads the fold-k content table, as in training."""
    from mmrr.v3.ranker.groups import ws5_train_fold
    from mmrr.v3.ranker.settings import layout, select
    from mmrr.v3.ranker.train import item_tables, to_rows

    torch.set_num_threads(threads)
    model, blob = load_checkpoint(model_path)
    cfg = blob["config"]
    if cfg["pool"] != "ws5":
        raise ValueError("teacher scores are for WS5 pools")
    lay, code = from_checkpoint(blob), layout(cfg["pool"])
    item_ids = blob["item_ids"].numpy()
    if model.content is not None:
        if store is None:
            from mmrr.v3.items.store import ItemStore

            store = ItemStore.published()
        ids, tables = item_tables(store, cfg)
        if not np.array_equal(ids, item_ids):
            raise contracts.ContractError("item table differs from the checkpoint's")
        model.content = tables[fold][None].float().contiguous()
    qids, parts = [], []

    @torch.inference_mode()
    def sink(batch):
        feats = torch.from_numpy(select(batch["features"], code, lay).astype(np.float32))
        hist = torch.from_numpy(to_rows(item_ids, batch["history"]))
        cand = torch.from_numpy(to_rows(item_ids, batch["candidates"]))
        out = []
        for lo in range(0, len(cand), 64):
            sl = slice(lo, lo + 64)
            out.append(model(hist[sl], cand[sl], feats[sl], torch.zeros(len(cand[sl]), dtype=torch.long)).float())
        logits = torch.cat(out).masked_fill(cand == 0, float("-inf")).numpy()
        qids.append(np.asarray(batch["query_id"]).astype(str))
        parts.append(logits)

    record = ws5_train_fold(cfg, fold, None, limit, sink=sink, all_candidates=True)
    path = output / "train" / f"fold{fold}_scores.npz"
    path.parent.mkdir(parents=True, exist_ok=True)
    np.savez(path, query_id=np.concatenate(qids), scores=np.concatenate(parts).astype(np.float32))
    log(f"teacher scores fold {fold}: {record['groups']} rows, {record['seconds']:.0f}s -> {path}")
    return path
