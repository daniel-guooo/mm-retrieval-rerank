"""Batch slates for a whole split (``v3-slate``): inputs, the lambda sweep, ablations and outputs.

Inputs are a candidate manifest (4.2: one row per query with ``candidates``, ``route_scores``,
``route_ranks``) and ranker scores aligned with it (``candidates`` + ``scores``). Rows are joined by
``query_id`` when present, else by ``user`` (frozen V2 files), and checked against the V3 query table.
Until WS5/WS6 publish, the frozen V2 validation Top-400 pool and its DIN scores stand in.
``serve_queries`` instead builds the inputs by running ``recommend()``'s stages up to the ranker
(``Recommender.prepare``), so the sweep sees exactly what serving arranges, fallbacks included.
"""
from __future__ import annotations

import json
from dataclasses import dataclass
from pathlib import Path
from time import perf_counter
from typing import Mapping, Sequence

import numpy as np

from mmrr.artifacts import sha256
from mmrr.io import read_jsonl
from mmrr.v3 import contracts, paths
from mmrr.v3.config import config_hash, sidecar
from mmrr.v3.slate import metrics as slate_metrics
from mmrr.v3.slate.items import SlateItems
from mmrr.v3.slate.policy import SlatePolicy, ranker_order, with_rules
from mmrr.v3.slate.types import Pool, Slate, rank_of

STAND_IN = "seed_outputs/v2_reference/val_frozen_v2"
CANDIDATE_NAMES = ("candidates_val.jsonl", "val/candidates.jsonl", "candidates.jsonl", "candidates_top400.jsonl")
SCORE_NAMES = ("scores_val.jsonl", "val/scores.jsonl", "scores.jsonl", "din_scores.jsonl")


@dataclass
class Query:
    query_id: str
    user: str
    target: int | None
    pool: Pool
    scores: np.ndarray
    fallbacks: list | None = None          # per query (serve inputs); else the run-wide value in export
    versions: dict | None = None


def find_file(path: Path, names: Sequence[str]) -> Path:
    path = Path(path)
    if path.is_file():
        return path
    for name in names:
        if (path / name).is_file():
            return path / name
    raise FileNotFoundError(f"none of {list(names)} under {path}")


def default_inputs(split: str = "val") -> tuple[Path, Path, str]:
    """WS5 pool_v1 / WS6 ranker_v1 when published, else the frozen V2 stand-ins."""
    root = paths.shared_root()
    if root is None:
        raise FileNotFoundError("No shared store: set MMRR_SHARED_ROOT")
    ws5, ws6 = root / "artifacts" / "ws5" / "pool_v1", root / "artifacts" / "ws6" / "ranker_v1"
    if ws5.is_dir() and ws6.is_dir():
        contracts.verify_published(ws5)
        contracts.verify_published(ws6)
        return find_file(ws5, CANDIDATE_NAMES[:3]), find_file(ws6, SCORE_NAMES[:3]), "ws5_pool_v1+ws6_ranker_v1"
    if split != "val":
        raise FileNotFoundError("stand-in inputs exist for the validation split only")
    base = root / STAND_IN
    return base / "candidates_top400.jsonl", base / "din_scores.jsonl", "v2_frozen_standin"


def load_queries(candidates: Path, scores: Path, query_table: Path, split: str = "val",
                 limit: int | None = None) -> tuple[list[Query], dict]:
    table = contracts.read_queries(query_table)
    if set(table["split"]) != {split}:
        raise contracts.ContractError(f"{query_table}: expected only {split} queries")
    by_user = {str(u): (str(q), int(t)) for u, q, t in zip(table["user"], table["query_id"], table["target"])}
    by_query = {q: (u, t) for u, (q, t) in by_user.items()}

    def key_of(row) -> str:
        if row.get("query_id"):
            return str(row["query_id"])
        if str(row["user"]) not in by_user:
            raise contracts.ContractError(f"user {row['user']} is not a {split} query")
        return by_user[str(row["user"])][0]

    score_rows = {}
    for row in read_jsonl(scores):
        if len(row["candidates"]) != len(row["scores"]):
            raise contracts.ContractError(f"score row {row.get('query_id', row.get('user'))}: misaligned")
        score_rows[key_of(row)] = row
    out, versions = [], set()
    for row in read_jsonl(candidates):
        qid = key_of(row)
        user, target = by_query[qid]
        if row.get("target") is not None and int(row["target"]) != target:
            raise contracts.ContractError(f"{qid}: candidate target differs from the query table")
        srow = score_rows.get(qid)
        if srow is None:
            raise contracts.ContractError(f"{qid}: no ranker scores")
        if list(srow["candidates"]) != list(row["candidates"]):
            raise contracts.ContractError(f"{qid}: score candidates differ from the pool")
        pool = Pool.from_row(row)
        versions.add(pool.version or "v2-hybrid-400")
        out.append(Query(qid, user, target, pool, np.asarray(srow["scores"], dtype=np.float64)))
        if limit and len(out) >= limit:
            break
    if not limit and len(out) != len(table):
        raise contracts.ContractError(f"{len(out)} pools for {len(table)} {split} queries")
    info = {"candidates": {"name": Path(candidates).name, "sha256": sha256(candidates)},
            "scores": {"name": Path(scores).name, "sha256": sha256(scores)},
            "queries": {"name": Path(query_table).name, "sha256": sha256(query_table)},
            "pool_versions": sorted(versions), "n_queries": len(out)}
    return out, info


def serve_queries(recommender, query_table: Path, split: str = "val", limit: int | None = None,
                  log=print) -> tuple[list[Query], dict]:
    """Inputs from ``recommend()`` itself: each query's pool and scores after pre-rank and ranker."""
    table = contracts.read_queries(query_table)
    if set(table["split"]) != {split}:
        raise contracts.ContractError(f"{query_table}: expected only {split} queries")
    table = table.sort_values("query_id")
    if limit:
        table = table.head(limit)
    out, codes, versions, timing, recalled = [], {}, {}, {}, []
    t0 = perf_counter()
    for n, (qid, user, history, target) in enumerate(zip(table["query_id"], table["user"], table["history"],
                                                        table["target"]), 1):
        prepared = recommender.prepare([int(i) for i in history], request_id=str(qid))
        key = ",".join(prepared.fallbacks) or "none"
        codes[key] = codes.get(key, 0) + 1
        for stage, value in prepared.versions.items():
            versions.setdefault(stage, {}).setdefault(str(value), 0)
            versions[stage][str(value)] += 1
        previous = prepared.start
        for stage in ("user_model", "retrieval", "prerank", "ranker"):
            if stage in prepared.marks:
                timing.setdefault(stage, []).append((prepared.marks[stage] - previous) * 1000.0)
                previous = prepared.marks[stage]
        retrieved = prepared.retrieved_items if prepared.retrieved_items is not None else prepared.pool.items
        recalled.append((int(target) in set(int(i) for i in retrieved), len(retrieved)))
        out.append(Query(str(qid), str(user), int(target), prepared.pool, np.asarray(prepared.scores, np.float64),
                         list(prepared.fallbacks), {k: v for k, v in prepared.versions.items() if v is not None}))
        if n % 1000 == 0:
            log(f"  prepared {n}/{len(table)} queries ({perf_counter() - t0:.0f}s)")
    info = {"queries": {"name": Path(query_table).name, "sha256": sha256(query_table)},
            "serve_config": dict(recommender.cfg), "n_queries": len(out),
            "retrieval_recall": float(np.mean([hit for hit, _ in recalled])) if recalled else 0.0,
            "retrieval_pool_size": float(np.mean([size for _, size in recalled])) if recalled else 0.0,
            "fallbacks": dict(sorted(codes.items(), key=lambda kv: -kv[1])), "model_versions": versions,
            "stage_ms": {stage: {"p50": float(np.percentile(v, 50)), "p95": float(np.percentile(v, 95))}
                         for stage, v in timing.items()},
            "pool_versions": sorted({str(getattr(q.pool, "version", None)) for q in out})}
    return out, info


def run(queries: Sequence[Query], policy: SlatePolicy) -> list[Slate]:
    return [policy.arrange(q.pool, q.scores) for q in queries]


def ranks_before(queries: Sequence[Query]) -> dict[str, int | None]:
    out = {}
    for q in queries:
        items = np.asarray(q.pool.items, dtype=np.int64)
        order = items[ranker_order(items, q.scores)]
        out[q.query_id] = rank_of(order.tolist(), q.target)
    return out


def ranks_after(queries: Sequence[Query], slates: Sequence[Slate]) -> dict[str, int | None]:
    return {q.query_id: rank_of(s.order, q.target) for q, s in zip(queries, slates, strict=True)}


def before_lists(queries: Sequence[Query], k: int) -> list[list[int]]:
    out = []
    for q in queries:
        items = np.asarray(q.pool.items, dtype=np.int64)
        out.append(items[ranker_order(items, q.scores)[:k]].tolist())
    return out


def rule_stats(slates: Sequence[Slate]) -> dict:
    n = max(len(slates), 1)
    explore = {}
    for s in slates:
        state = s.applied.get("explore", "off")
        explore[state] = explore.get(state, 0) + 1
    changed = sum(any(r != "rank" for r in s.reasons) for s in slates)
    return {"slates_changed": changed / n,
            "mmr_swaps_per_slate": sum(s.applied.get("mmr_swaps", 0) for s in slates) / n,
            "dispersal_swaps_per_slate": sum(s.applied.get("dispersal_swaps", 0) for s in slates) / n,
            "explore": {key: value / n for key, value in sorted(explore.items())}}


def evaluate(queries: Sequence[Query], slates: Sequence[Slate], items: SlateItems, cfg: Mapping,
             before: Mapping[str, int | None] | None = None, samples: int = 2000) -> dict:
    k, low = cfg["k"], cfg["lowfreq_max_train_freq"]
    targets = [q.target for q in queries]
    before = before or ranks_before(queries)
    after = ranks_after(queries, slates)
    keys = [q.query_id for q in queries]
    out = {"before": slate_metrics.evaluate(items, before_lists(queries, k), [before[q] for q in keys], targets, k, low),
           "after": slate_metrics.evaluate(items, [s.items for s in slates], [after[q] for q in keys], targets, k, low),
           "rules": rule_stats(slates)}
    out["delta"] = {name: (out["after"][name] - out["before"][name])
                    for name in out["before"] if isinstance(out["before"][name], float)
                    and isinstance(out["after"].get(name), float)}
    if samples:
        out["paired"] = {m: slate_metrics.compare(before, after, m, samples) for m in ("NDCG@10", "HR@10")}
    return out


def choose_lambda(curve: Sequence[Mapping], max_drop: float) -> float:
    """Smallest lambda whose NDCG@10 drop is <= max_drop, scanning down from 1 and stopping at the
    first lambda that breaks the bound (so a noisy dip never skips over a failing value)."""
    chosen = 1.0
    for point in sorted(curve, key=lambda p: -p["lambda"]):
        if point["ndcg_drop"] > max_drop:
            break
        chosen = point["lambda"]
    return chosen


def lambda_curve(queries, items, cfg, before, base, *, others: bool, log=print) -> list[dict]:
    """NDCG@10 and diversity per lambda; ``others`` keeps the config's dispersal/explore switches,
    otherwise MMR runs alone."""
    curve = []
    for lam in sorted(set(cfg["lambda_grid"]) | {1.0}, reverse=True):
        flags = {} if others else {"dispersal": False, "explore": False}
        variant = with_rules(cfg, mmr=True, mmr_lambda=lam, **flags)
        result = evaluate(queries, run(queries, SlatePolicy(items, variant)), items, variant, before, samples=0)
        point = {"lambda": lam, "NDCG@10": result["after"]["NDCG@10"], "HR@10": result["after"]["HR@10"],
                 "ndcg_drop": base["NDCG@10"] - result["after"]["NDCG@10"],
                 **{m: result["after"][m] for m in ("ILD@10", "cluster_entropy@10", "coverage@10",
                                                    "lowfreq_share@10", "lowfreq_HR@10")}}
        curve.append(point)
        log(f"{'with rules' if others else 'mmr only':>10} lambda={lam:.2f} NDCG@10={point['NDCG@10']:.5f} "
            f"drop={point['ndcg_drop']:+.5f} ILD@10={point['ILD@10']:.4f}")
    return curve


def sweep(queries: Sequence[Query], items: SlateItems, cfg: Mapping, log=print) -> dict:
    """Lambda selection and rule ablations (design 9.1, 11.5 WS7 row).

    The chosen lambda is the smallest one whose NDCG@10 drop, with the config's other rules switched as
    configured, stays within ``max_ndcg_drop``; the MMR-only curve is reported next to it."""
    before = ranks_before(queries)
    base = slate_metrics.evaluate(items, before_lists(queries, cfg["k"]), [before[q.query_id] for q in queries],
                                  [q.target for q in queries], cfg["k"], cfg["lowfreq_max_train_freq"])
    mmr_only = lambda_curve(queries, items, cfg, before, base, others=False, log=log)
    with_others = lambda_curve(queries, items, cfg, before, base, others=True, log=log)
    lam = choose_lambda(with_others, cfg["max_ndcg_drop"])
    ablations = {}
    variants = {"none": dict(mmr=False, dispersal=False, explore=False),
                "mmr": dict(mmr=True, dispersal=False, explore=False),
                "dispersal": dict(mmr=False, dispersal=True, explore=False),
                "explore": dict(mmr=False, dispersal=False, explore=True),
                "mmr+dispersal": dict(mmr=True, dispersal=True, explore=False),
                "mmr+explore": dict(mmr=True, dispersal=False, explore=True),
                "all": dict(mmr=True, dispersal=True, explore=True)}
    for name, flags in variants.items():
        variant = with_rules(cfg, mmr_lambda=lam, **flags)
        result = evaluate(queries, run(queries, SlatePolicy(items, variant)), items, variant, before, samples=2000)
        ablations[name] = {"after": result["after"], "rules": result["rules"],
                           "paired_NDCG@10": result["paired"]["NDCG@10"], "paired_HR@10": result["paired"]["HR@10"]}
        log(f"{name:>14}: NDCG@10={result['after']['NDCG@10']:.5f} HR@10={result['after']['HR@10']:.4f} "
            f"ILD@10={result['after']['ILD@10']:.4f} entropy={result['after']['cluster_entropy@10']:.3f}")
    dispersal_variants = {}
    for name, keys, cap in (("adjacent_l1+tag_cap3", ["semantic_id_level1", "primary_hashtag"], 3),
                            ("cap3_only", [], 3), ("cap4_only", [], 4),
                            ("adjacent_l1_only", ["semantic_id_level1"], cfg["k"]),
                            ("adjacent_tag_only", ["primary_hashtag"], cfg["k"])):
        variant = dict(cfg)
        variant["dispersal"] = {**cfg["dispersal"], "enabled": True, "adjacent_keys": keys, "max_per_cluster": cap}
        variant = with_rules(variant, mmr=False, explore=False)
        result = evaluate(queries, run(queries, SlatePolicy(items, variant)), items, variant, before, samples=0)
        dispersal_variants[name] = {"after": result["after"], "rules": result["rules"],
                                    "ndcg_drop": base["NDCG@10"] - result["after"]["NDCG@10"]}
        log(f"dispersal {name:>22}: drop={dispersal_variants[name]['ndcg_drop']:+.5f} "
            f"entropy={result['after']['cluster_entropy@10']:.3f}")
    return {"baseline": base, "curve_mmr_only": mmr_only, "curve_with_rules": with_others, "chosen_lambda": lam,
            "max_ndcg_drop": cfg["max_ndcg_drop"],
            "rules_in_curve": {"dispersal": cfg["dispersal"]["enabled"], "explore": cfg["explore"]["enabled"]},
            "ablations": ablations, "dispersal_variants": dispersal_variants}


def export(output: Path, queries: Sequence[Query], slates: Sequence[Slate], policy: SlatePolicy, info: Mapping,
           result: Mapping, extra: Mapping | None = None, extra_files: Mapping | None = None) -> dict:
    """slate.jsonl (validate_slate_row), ranks.jsonl, ranks_before.jsonl, metrics.json, slate_config.json, meta.json."""
    from mmrr.artifacts import new_directory, save_json
    from mmrr.io import write_jsonl

    before = ranks_before(queries)
    with new_directory(output) as stage:
        fallback = list((extra or {}).get("fallbacks", []))
        level = int((extra or {}).get("fallback_level", 0))
        versions = dict((extra or {}).get("model_versions", {}))

        def rows():
            from mmrr.v3.serve import fallback_level

            for q, s in zip(queries, slates, strict=True):
                if q.fallbacks is not None:
                    s.fallbacks, s.fallback_level = list(q.fallbacks), fallback_level(q.fallbacks)
                else:
                    s.fallbacks, s.fallback_level = fallback, level
                s.model_versions = {**versions, **(q.versions or {}), **s.model_versions}
                row = s.to_row(q.query_id, q.user, q.target, target_rank_before=before[q.query_id])
                contracts.validate_slate_row(row)
                yield row

        count = write_jsonl(stage / "slate.jsonl", rows())
        write_jsonl(stage / "ranks.jsonl", ({"query_id": q.query_id, "user": q.user, "target": q.target,
                                             "rank": rank_of(s.order, q.target)} for q, s in zip(queries, slates)))
        write_jsonl(stage / "ranks_before.jsonl", ({"query_id": q.query_id, "user": q.user, "target": q.target,
                                                    "rank": before[q.query_id]} for q in queries))
        save_json(stage / "metrics.json", dict(result))
        save_json(stage / "slate_config.json", policy.cfg)
        for name, payload in (extra_files or {}).items():
            save_json(stage / name, payload)
        meta = {**contracts.provenance(), **sidecar(policy.cfg), "split": (extra or {}).get("split", "val"),
                "fold": None, "seed": (extra or {}).get("seed", 2025), "n_queries": count,
                "inputs": dict(info), "items": policy.items.versions, "fallbacks": fallback,
                "fallback_level": level, "model_versions": versions,
                "files": {name: sha256(stage / name) for name in
                          ("slate.jsonl", "ranks.jsonl", "ranks_before.jsonl", "metrics.json", "slate_config.json",
                           *(extra_files or {}))}}
        save_json(stage / "meta.json", meta)
    return meta


def write_json(path: Path, payload) -> None:
    path.parent.mkdir(parents=True, exist_ok=True)
    path.write_text(json.dumps(payload, indent=2, ensure_ascii=False), encoding="utf-8")


__all__ = ["Query", "load_queries", "serve_queries", "run", "evaluate", "sweep", "export", "choose_lambda", "default_inputs",
           "config_hash"]
