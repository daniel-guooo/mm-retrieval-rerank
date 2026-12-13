"""One evaluation path for every declared system, on validation (three seeds) and, once, on test.

Every system reduces to one 1-based target rank per query (None = not in the list), keyed by ``query_id``, so
all comparisons are paired over the same users. Serve systems run ``Recommender.prepare`` (user model, routes,
merge, pre-rank, ranker) for each query and then the slate rules, exactly as ``recommend()`` serves them; their
ranker order before the rules is kept as ``<name>_before_slate``. Single models rank the whole catalog with
watched items excluded and ties broken by item id (WS4 ``rank_of``). The V2 reference is the frozen replay.
"""
from __future__ import annotations

import gc
import json
from dataclasses import dataclass, field
from pathlib import Path
from time import perf_counter
from typing import Mapping, Sequence

import numpy as np

from mmrr.artifacts import save_json
from mmrr.io import write_jsonl
from mmrr.v3 import contracts, paths
from mmrr.v3.eval import metrics as rank_metrics
from mmrr.v3.release import spec

LIST_KEYS = ("coverage@10", "ILD@10", "cluster_entropy@10", "lowfreq_share@10", "novelty@10", "exposure_gini@10",
             "lowfreq_HR@10")


@dataclass
class SystemResult:
    name: str
    kind: str
    seed: int | None
    ranks: dict[str, int | None]
    metrics: dict
    info: dict = field(default_factory=dict)
    users: dict[str, str] = field(default_factory=dict)
    targets: dict[str, int] = field(default_factory=dict)

    def write_ranks(self, directory: Path) -> Path:
        directory.mkdir(parents=True, exist_ok=True)
        path = directory / "ranks.jsonl"
        write_jsonl(path, ({"query_id": q, "user": self.users.get(q, q.split("__")[0]), "target": self.targets.get(q),
                            "rank": r} for q, r in sorted(self.ranks.items())))
        return path


def query_table(split: str, path: Path | None = None, limit: int | None = None):
    table = contracts.read_queries(path or paths.queries_dir() / f"{split}.parquet", split).sort_values("query_id")
    return table.head(limit) if limit else table


def accuracy(ranks: Mapping[str, int | None]) -> dict:
    values = [ranks[q] for q in sorted(ranks)]
    return rank_metrics.summarize(values)


def _slate_items():
    from mmrr.v3.slate.items import SlateItems
    from mmrr.v3.slate.policy import SCHEMA as SLATE_SCHEMA
    from mmrr.v3.config import load_config
    from mmrr.v3.serve import resolve

    cfg = load_config(resolve(spec.base_serve(spec.load())["slate"]), SLATE_SCHEMA)
    return SlateItems.published(vectors=cfg["vectors"], semantic_ids=cfg["semantic_ids"]), cfg


def list_metrics(items, lists, ranks, targets, k: int = 10, lowfreq: int = 10) -> dict:
    from mmrr.v3.slate import metrics as slate_metrics

    out = slate_metrics.evaluate(items, lists, ranks, targets, k, lowfreq)
    return {key: out.get(key) for key in LIST_KEYS}


def evaluate_serve(name: str, serve_cfg: Mapping, split: str, table_path: Path, *, seed: int | None,
                   limit: int | None = None, output: Path | None = None, log=print) -> list[SystemResult]:
    """Run one serving chain over a split; returns the system after the slate rules and before them."""
    from mmrr.v3.serve import Recommender, fallback_level
    from mmrr.v3.slate import batch

    t0 = perf_counter()
    recommender = Recommender.from_config(dict(serve_cfg))
    if recommender.c.slate is None or recommender.c.items is None:
        raise RuntimeError(f"{name}: slate rules failed to load ({recommender.c.startup_fallbacks})")
    queries, info = batch.serve_queries(recommender, table_path, split, limit, log=log)
    policy, items = recommender.c.slate, recommender.c.items
    slates = batch.run(queries, policy)
    result = batch.evaluate(queries, slates, items, policy.cfg, samples=0)
    if output is not None:
        extra = {"split": split, "seed": seed or 0, "fallbacks": [], "fallback_level": 0, "model_versions": {}}
        batch.export(output, queries, slates, policy, info, result, extra)
    after, before = batch.ranks_after(queries, slates), batch.ranks_before(queries)
    users = {q.query_id: q.user for q in queries}
    targets = {q.query_id: int(q.target) for q in queries}
    levels = {}
    for q in queries:
        level = str(fallback_level(q.fallbacks or []))
        levels[level] = levels.get(level, 0) + 1
    pool_recall = float(np.mean([q.target in set(q.pool.items) for q in queries])) if queries else 0.0
    common = {"retrieval_recall": info["retrieval_recall"], "retrieval_pool_size": info["retrieval_pool_size"],
              f"Recall@{serve_cfg['prerank_keep']}": pool_recall}
    run_info = {"fallbacks": info["fallbacks"], "fallback_levels": levels, "model_versions": info["model_versions"],
                "stage_ms": info["stage_ms"], "rules": result["rules"], "seconds": perf_counter() - t0,
                "slate_version": getattr(policy, "version", None)}
    systems = []
    for suffix, ranks, part in (("", after, "after"), ("_before_slate", before, "before")):
        metrics = {**accuracy(ranks), **{k: result[part].get(k) for k in LIST_KEYS}, **common}
        systems.append(SystemResult(name + suffix, "serve" if not suffix else "serve_before_slate", seed, ranks,
                                    metrics, run_info, users, targets))
    del recommender, queries, slates
    gc.collect()
    return systems


def _load_single(kind: str, path: str):
    from mmrr.v3.serve import resolve

    root = resolve(path)
    if (root / "MANIFEST.json").is_file():
        contracts.verify_published(root)
    if kind == "user_model":
        from mmrr.v3.user_model.api import UserModel

        return UserModel.load(root, None)
    from mmrr.v3.baselines.api import BaselineUserModel

    return BaselineUserModel.load(root)


def full_catalog_ranks(scores: np.ndarray, item_ids: np.ndarray, targets: Sequence[int]) -> list[int | None]:
    """1-based rank of each target over ``item_ids`` (ties by position = ascending item id); None if unknown
    or excluded (-inf, i.e. already watched)."""
    position = {int(i): n for n, i in enumerate(item_ids)}
    out = []
    for row, target in enumerate(targets):
        index = position.get(int(target))
        if index is None or not np.isfinite(scores[row, index]):
            out.append(None)
            continue
        own = scores[row, index]
        out.append(1 + int((scores[row] > own).sum()) + int((scores[row, :index] == own).sum()))
    return out


def top_lists(scores: np.ndarray, item_ids: np.ndarray, k: int) -> list[list[int]]:
    out = []
    for row in scores:
        head = np.argpartition(-row, k)[:k * 4] if len(row) > k * 4 else np.arange(len(row))
        order = head[np.lexsort((head, -row[head]))][:k]
        out.append([int(item_ids[i]) for i in order])
    return out


def evaluate_single(name: str, kind: str, path: str, split: str, table, *, items=None, seed: int | None = None,
                    batch_size: int = 500) -> SystemResult:
    model = _load_single(kind, path)
    item_ids = np.asarray(model.item_ids if hasattr(model, "item_ids") else model.catalog.item_ids)
    ranks, lists, users, targets = {}, [], {}, {}
    qids, histories, tgts = list(table["query_id"]), list(table["history"]), list(table["target"])
    for lo in range(0, len(qids), batch_size):
        hist = [[int(i) for i in h] for h in histories[lo:lo + batch_size]]
        state = model.encode(hist)
        scores = np.asarray(model.score_all(state), dtype=np.float32)
        for qid, rank in zip(qids[lo:lo + batch_size], full_catalog_ranks(scores, item_ids, tgts[lo:lo + batch_size])):
            ranks[str(qid)] = rank
        lists += top_lists(scores, item_ids, 10)
    for qid, user, target in zip(qids, table["user"], tgts):
        users[str(qid)], targets[str(qid)] = str(user), int(target)
    metrics = accuracy(ranks)
    if items is not None:
        metrics.update(list_metrics(items, lists, [ranks[str(q)] for q in qids], [int(t) for t in tgts]))
    return SystemResult(name, kind, seed, ranks, metrics, {"path": path}, users, targets)


def v2_lists(split: str, k: int = 10) -> dict[str, list[int]] | None:
    """Frozen V2 top-k lists (DIN rerank order) keyed by user, where the bundle has them: val only."""
    if split != "val":
        return None
    path = paths.shared_root() / "seed_outputs" / "v2_reference" / "val_frozen_v2" / "din_scores.jsonl"
    if not path.is_file():
        return None
    out = {}
    with path.open(encoding="utf-8") as handle:
        for line in handle:
            row = json.loads(line)
            out[str(row["user"])] = [int(i) for i in row["reranked"][:k]]
    return out


def evaluate_v2(name: str, split: str, table, *, allow_test: bool = False, items=None) -> SystemResult:
    by_user = rank_metrics.v2_reference_ranks(split, allow_test=allow_test)
    ranks, users, targets = {}, {}, {}
    for qid, user, target in zip(table["query_id"], table["user"], table["target"]):
        if str(user) not in by_user:
            raise contracts.ContractError(f"V2 reference has no rank for {split} user {user}")
        ranks[str(qid)], users[str(qid)], targets[str(qid)] = by_user[str(user)], str(user), int(target)
    metrics = accuracy(ranks)
    lists = v2_lists(split) if items is not None else None
    if lists is not None:
        qids = sorted(ranks)
        if all(users[q] in lists for q in qids):
            metrics.update(list_metrics(items, [lists[users[q]] for q in qids], [ranks[q] for q in qids],
                                        [targets[q] for q in qids]))
    return SystemResult(name, "v2_reference", None, ranks, metrics, {}, users, targets)


HISTORY_BUCKETS = (("4", 4, 4), ("5", 5, 5), ("6-10", 6, 10), (">10", 11, None))
FREQ_BUCKETS = (("0", 0, 0), ("1-10", 1, 10), ("11-100", 11, 100), (">100", 101, None))


def _bucket(value: int, buckets) -> str:
    for name, lo, hi in buckets:
        if value >= lo and (hi is None or value <= hi):
            return name
    return "other"


def grouped(systems: Sequence[SystemResult], table, items) -> dict:
    """Design doc 11.1 groups: HR@10 / NDCG@10 per history length and per target training frequency."""
    qids = [str(q) for q in table["query_id"]]
    lengths = dict(zip(qids, (len(h) for h in table["history"])))
    freq = dict(zip(qids, (int(f) for f in items.freq(items.rows([int(t) for t in table["target"]])))))
    out = {}
    for axis, key, buckets in (("history_len", lengths, HISTORY_BUCKETS), ("target_train_freq", freq, FREQ_BUCKETS)):
        groups = {}
        for qid in qids:
            groups.setdefault(_bucket(key[qid], buckets), []).append(qid)
        out[axis] = {}
        for name, _, _ in buckets:
            members = groups.get(name, [])
            out[axis][name] = {"n": len(members), **{
                system.name: {"HR@10": rank_metrics.hr([system.ranks[q] for q in members], 10),
                              "NDCG@10": rank_metrics.ndcg([system.ranks[q] for q in members], 10)}
                for system in systems if all(q in system.ranks for q in members)}}
    return out


def paired(baseline: SystemResult, variant: SystemResult, metrics: Sequence[str], samples: int,
           seed: int) -> dict:
    return {m: rank_metrics.paired_bootstrap(baseline.ranks, variant.ranks, m, samples, seed) for m in metrics}


def evaluate_controls(controls: Sequence[Mapping], cfg: Mapping, split: str, *, limit: int | None = None,
                      output: Path | None = None, allow_test: bool = False, log=print) -> list[SystemResult]:
    """Evaluate the given declared controls on one split, in declaration order."""
    if split == "test" and not allow_test:
        raise PermissionError("the test split is evaluated once, by v3-test-once, after the freeze")
    table_path = paths.queries_dir() / f"{split}.parquet"
    table = query_table(split, table_path, limit)
    base = spec.base_serve(cfg)
    items = None
    out: list[SystemResult] = []
    for control in controls:
        name, kind = control["name"], control["kind"]
        log(f"== {name} ({kind}) on {split}")
        if kind == "v2_reference":
            if items is None and split == "val":
                items, _ = _slate_items()
            out.append(evaluate_v2(name, split, table, allow_test=allow_test, items=items))
        elif kind == "serve":
            serve_cfg = spec.eval_serve_config(cfg, control, base)
            if not control.get("overrides"):
                spec.check_chain(serve_cfg)
            out += evaluate_serve(name, serve_cfg, split, table_path, seed=control["seed"], limit=limit,
                                  output=output / name if output else None, log=log)
        else:
            if items is None:
                items, _ = _slate_items()
            out.append(evaluate_single(name, kind, control["path"], split, table, items=items,
                                       seed=control.get("seed")))
        log(f"   {out[-1].name}: HR@10 {out[-1].metrics['HR@10']:.4f} NDCG@10 {out[-1].metrics['NDCG@10']:.5f}")
        if output is not None:
            for system in out:
                if not (output / system.name / "ranks.jsonl").exists():
                    system.write_ranks(output / system.name)
    return out


def compare_all(systems: Sequence[SystemResult], cfg: Mapping, reference: str = "v2_frozen",
                mainline: str | None = None) -> dict:
    """Every system against the V2 reference, and the mainline against every other system."""
    decision = cfg["decision"]
    by_name = {s.name: s for s in systems}
    out = {"vs_reference": {}, "mainline_vs": {}}
    if reference in by_name:
        for system in systems:
            if system.name != reference:
                out["vs_reference"][system.name] = paired(by_name[reference], system, decision["metrics"],
                                                         decision["samples"], decision["bootstrap_seed"])
    if mainline and mainline in by_name:
        for system in systems:
            if system.name not in (mainline, reference):
                out["mainline_vs"][system.name] = paired(system, by_name[mainline], decision["metrics"],
                                                        decision["samples"], decision["bootstrap_seed"])
    return out


def decide(per_seed: Sequence[Mapping], decision: Mapping) -> dict:
    """Design doc 11.3 on the per-seed comparisons against V2: CI low > 0 on >= required seeds, mean diff > 0,
    latency within budget (seeds without a measurement are reported as unmeasured)."""
    metric = decision["metric"]
    diffs = [s["paired"][metric]["diff"] for s in per_seed]
    lows = [s["paired"][metric]["ci_low"] for s in per_seed]
    hr10 = [s["metrics"]["HR@10"] for s in per_seed]
    p95 = [s.get("p95_ms") for s in per_seed]
    measured = [p for p in p95 if p is not None]
    out = {"metric": metric, "seeds": [s["seed"] for s in per_seed], "diff": diffs, "ci_low": lows,
           "n_ci_low_positive": int(sum(low > 0 for low in lows)), "mean_diff": float(np.mean(diffs)) if diffs else None,
           "HR@10": hr10, "mean_HR@10": float(np.mean(hr10)) if hr10 else None, "p95_ms": p95,
           "latency_ok": bool(measured) and all(p < decision["p95_budget_ms"] for p in measured),
           "latency_measured_seeds": len(measured)}
    out["significant"] = out["n_ci_low_positive"] >= decision["required_seeds"]
    out["hr10_gate_met"] = out["mean_HR@10"] is not None and out["mean_HR@10"] >= decision["hr10_gate"]
    out["adopted"] = bool(out["significant"] and (out["mean_diff"] or 0) > 0 and out["latency_ok"])
    return out


def run_record(system: SystemResult, split: str, comparison: Mapping | None, *, run_id: str, history_len: int,
               config_sha256: str, artifact_dir: str, frozen: Mapping | None = None, p95_ms: float | None = None,
               note: str = "") -> dict:
    metrics = {k: v for k, v in system.metrics.items() if v is None or isinstance(v, (int, float))}
    metrics["p95_ms"] = p95_ms
    metrics.setdefault("Recall@400", None)
    for metric, result in (comparison or {}).items():
        metrics[f"vs_v2_{metric}_diff"] = result["diff"]
        metrics[f"vs_v2_{metric}_ci_low"] = result["ci_low"]
        metrics[f"vs_v2_{metric}_ci_high"] = result["ci_high"]
    record = {"run_id": run_id, "workstream": "WS9", "split": split, "protocol": "A", "history_len": history_len,
              "seed": system.seed if system.seed is not None else 0, "metrics": metrics,
              "config_sha256": config_sha256, "artifact_dir": artifact_dir, "system": system.name,
              "kind": system.kind, "note": note}
    if frozen is not None:
        record.update(frozen=True, frozen_sha256=frozen["sha256"])
    return record


def write_summary(path: Path, payload: Mapping) -> None:
    path.parent.mkdir(parents=True, exist_ok=True)
    save_json(path, json.loads(json.dumps(payload, default=float)))
