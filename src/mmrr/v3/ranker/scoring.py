"""Scoring with a trained WS6 ranker: the Scorer interface, validation export, metrics against
V2 DIN on the same pool, top-10 hit decomposition and CPU latency (design doc 8.4)."""
from __future__ import annotations

import json
import math
from collections import Counter
from pathlib import Path
from time import perf_counter

import numpy as np
import torch

from mmrr.v3 import contracts, paths
from mmrr.v3.eval import metrics
from mmrr.v3.ranker import features as F
from mmrr.v3.ranker.groups import V2_VAL_POOL, build_arrays
from mmrr.v3.ranker.settings import from_checkpoint, layout, select
from mmrr.v3.ranker.train import Tensors, load_checkpoint, predict, ranks_with_ties, to_rows

POOL_BUCKETS = ((1, 10), (11, 50), (51, 100), (101, 200), (201, 400))


class RankerScorer:
    """Scorer (design doc 4.3): ``score(state, pools)`` -> one score array per pool, in pool order.

    A pool is any object with ``items`` and optional ``scores``, ``route_scores``, ``route_ranks``
    (the CandidatePool fields), or a candidate-row dict. Features use the full-data item tables,
    behaviour statistics and user model. CPU only.
    """

    def __init__(self, checkpoint: Path, *, store=None, behavior=None, user_model=None):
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

    @staticmethod
    def _row(history, pool) -> dict:
        if isinstance(pool, dict):
            return {**pool, "history": list(history)}
        items = list(pool.items)
        return {"query_id": "", "user": "", "history": list(history), "candidates": items,
                "scores": list(getattr(pool, "scores", None) or [0.0] * len(items)),
                "route_scores": getattr(pool, "route_scores", None) or {},
                "route_ranks": getattr(pool, "route_ranks", None) or {}}

    @torch.inference_mode()
    def score_rows(self, rows: list[dict]) -> list[np.ndarray]:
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
                                  self.config["history_len"], width, self.layout)
            feats = select(arrays["features"], self.layout, self.model_layout)  # ... and fed in the model's order
            logits = self.model(torch.from_numpy(to_rows(self.side.item_ids, arrays["history"])),
                                torch.from_numpy(to_rows(self.side.item_ids, arrays["candidates"])),
                                torch.from_numpy(feats), torch.zeros(len(batch), dtype=torch.long))
            for i, scores in zip(index, logits.numpy()):
                out[i] = scores
        return out

    def score(self, state, pools) -> list[np.ndarray]:
        return self.score_rows([self._row(h, p) for h, p in zip(state.histories, pools, strict=True)])


def v2_din_ranks() -> dict:
    """Frozen V2 validation ranks (three-route Top-400 + DIN), keyed by user."""
    return metrics.v2_reference_ranks("val")


def decomposition(rows: list[dict], ours: dict, v2: dict, routes=layout("v2_top400").routes) -> dict:
    """Top-10 hits new / kept / dropped vs V2 DIN, by target's original routes and pool-rank bucket."""
    table: dict = {"by_routes": {}, "by_pool_rank": {}}
    totals = Counter()
    for row in rows:
        pool_rank = row["target_rank"]
        if pool_rank is None:
            continue
        a = v2[str(row["user"])]
        b = ours[str(row["user"])]
        a_hit, b_hit = a is not None and a <= 10, b is not None and b <= 10
        kind = "kept" if a_hit and b_hit else "new" if b_hit else "dropped" if a_hit else None
        hit_routes = "+".join(r for r in routes if (row["route_ranks"].get(r) or [None] * pool_rank)[pool_rank - 1]
                              is not None) or "rrf_only"
        bucket = next(f"{lo}-{hi}" for lo, hi in POOL_BUCKETS if lo <= pool_rank <= hi)
        for key, value in (("by_routes", hit_routes), ("by_pool_rank", bucket)):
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


def coarse_keep(cfg: dict, rows: list[dict], width: int, keep: int) -> np.ndarray:
    """(n, width) mask of the candidates the coarse stage would pass on (top ``keep``)."""
    from mmrr.v3.ranker.groups import coarse_order, ws5_coarse_scores

    pre = ws5_coarse_scores(cfg, None)
    if pre is not None:
        pre_by_query = {str(q): s for q, s in zip(pre["query_id"], pre["scores"])}
    mask = np.zeros((len(rows), width), dtype=bool)
    for b, row in enumerate(rows):
        n = len(row["candidates"])
        seq = np.array([0 if r is None else r for r in (row.get("route_ranks") or {}).get("seq") or [0] * n])
        order = coarse_order(cfg, n, seq, None if pre is None else pre_by_query.get(row["query_id"]))
        mask[b, order[:keep]] = True
    return mask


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


def export_validation(model_path: Path, groups_dir: Path, output: Path, *, benchmark: int = 200,
                      threads: int = 4, keep: int | None = None, log=print) -> dict:
    """Score the fixed validation pool from prepared groups; write scores.jsonl, ranks.jsonl, metrics.json.

    V2 pool: the ranker scores all 400 candidates, compared with V2 DIN on the same pool.
    WS5 pool: also reported on the coarse top ``keep`` (prerank, else seq order), which is what the
    ranker sees in the V3 chain; that view is the one written to scores.jsonl / ranks.jsonl."""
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
    report = {"pool": cfg["pool"], "full_pool": summarise_ranks(
        data, ranks_with_ties(logits, data["candidates"], target), retrieval_full, by_user, lay.routes, v2)}
    view = "full_pool"
    if keep and cfg["pool"] == "ws5":
        mask = coarse_keep(cfg, rows, logits.shape[1], keep)
        logits = np.where(mask, logits, -np.inf)
        target = np.where((target >= 0) & mask[np.arange(len(target)), np.maximum(target, 0)], target, -1)
        retrieval = [None if t < 0 else int(t) + 1 for t in target]
        view = f"coarse_top{keep}"
        report[view] = summarise_ranks(data, ranks_with_ties(logits, data["candidates"], target), retrieval,
                                       by_user, lay.routes, v2)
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
    retrieval = [None if t < 0 else int(t) + 1 for t in target]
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
        total, model_only = [], []
        for i, row in enumerate(rows):
            start = perf_counter()
            scorer.score_rows([row])
            total.append(perf_counter() - start)
        def pct(values, q):
            return float(np.percentile(np.asarray(values[warmup:]) * 1000, q))
        out = {"candidates": candidates, "n_requests": len(rows) - warmup, "threads": 1,
               "p50_ms": pct(total, 50), "p95_ms": pct(total, 95)}
        log(json.dumps({"latency": out}))
        return out
    finally:
        torch.set_num_threads(previous)


def run_record(run_id: str, report: dict, cfg: dict, artifact_dir: str, seed: int) -> dict:
    m = report["metrics"]
    return {"run_id": run_id, "workstream": "WS6", "split": "val", "protocol": "A",
            "history_len": cfg["model"]["history_cap"], "seed": seed,
            "metrics": {"HR@10": m["HR@10"], "NDCG@10": m["NDCG@10"], "MRR": m["MRR"], "HR@3": m["HR@3"],
                        "Recall@400": m.get("Recall@400"), "cond_HR@10": m["cond_HR@10"],
                        "p95_ms": (report.get("latency") or {}).get("p95_ms")},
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
    return RankerScorer(root / "model.pt", store=store)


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
        from mmrr.v3.config import config_hash

        contracts.save_json(stage / "config.json", blob["config"])
        contracts.save_json(stage / "meta.json", {
            **contracts.provenance(), "name": name, "config_sha256": config_hash(blob["config"]),
            "features": blob["features"], "split": "val", "fold": None, "n_items": int(len(blob["item_ids"])),
            "pool": blob["config"]["pool"], "user_model": blob["config"]["user_model"],
            "files": {p.name: contracts.sha256(p) for p in sorted(stage.iterdir()) if p.is_file()}})
        return contracts.publish(stage, "WS6", name, note)
