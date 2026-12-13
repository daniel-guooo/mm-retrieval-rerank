"""Ranking metrics on 1-based target ranks (None = target not retrieved) and paired bootstrap.

All V3 evaluations reduce to one rank per query, aligned by ``query_id`` (or user for V2
reference files), so every comparison against V2 or between variants is paired.
"""
from __future__ import annotations

import json
import math
from pathlib import Path
from typing import Callable, Mapping, Sequence

import numpy as np

from mmrr.v3 import paths

Rank = int | None


def hr(ranks: Sequence[Rank], k: int) -> float:
    return float(np.mean([r is not None and r <= k for r in ranks])) if ranks else 0.0


def ndcg(ranks: Sequence[Rank], k: int) -> float:
    return float(np.mean([1.0 / math.log2(r + 1) if r is not None and r <= k else 0.0 for r in ranks])) \
        if ranks else 0.0


def mrr(ranks: Sequence[Rank], k: int | None = None) -> float:
    return float(np.mean([1.0 / r if r is not None and (k is None or r <= k) else 0.0 for r in ranks])) \
        if ranks else 0.0


def summarize(ranks: Sequence[Rank], retrieval_ranks: Sequence[Rank] | None = None) -> dict:
    out = {f"HR@{k}": hr(ranks, k) for k in (1, 3, 10, 20, 50)}
    out.update({f"NDCG@{k}": ndcg(ranks, k) for k in (3, 10)})
    out["MRR"] = mrr(ranks)
    if retrieval_ranks is not None:
        out.update({f"Recall@{k}": hr(retrieval_ranks, k) for k in (100, 200, 400)})
    return out


def per_query(ranks: Sequence[Rank], metric: str) -> np.ndarray:
    name, _, cutoff = metric.partition("@")
    k = int(cutoff) if cutoff else None
    if name in ("HR", "Recall"):
        return np.array([r is not None and r <= k for r in ranks], dtype=float)
    if name == "NDCG":
        return np.array([1.0 / math.log2(r + 1) if r is not None and r <= k else 0.0 for r in ranks])
    if name == "MRR":
        return np.array([1.0 / r if r is not None and (k is None or r <= k) else 0.0 for r in ranks])
    raise ValueError(f"unknown metric {metric!r}")


def paired_bootstrap(baseline: Mapping[str, Rank], variant: Mapping[str, Rank], metric: str = "HR@10",
                     samples: int = 2000, seed: int = 2025, alpha: float = 0.05) -> dict:
    """Mean difference (variant - baseline) with a percentile bootstrap interval over queries."""
    keys = sorted(baseline)
    if set(keys) != set(variant):
        raise ValueError("paired comparison needs the same queries in both runs")
    a = per_query([baseline[k] for k in keys], metric)
    b = per_query([variant[k] for k in keys], metric)
    diff = b - a
    rng = np.random.default_rng(seed)
    idx = rng.integers(0, len(diff), size=(samples, len(diff)))
    boot = diff[idx].mean(axis=1)
    low, high = np.quantile(boot, [alpha / 2, 1 - alpha / 2])
    return {"metric": metric, "n": len(diff), "baseline": float(a.mean()), "variant": float(b.mean()),
            "diff": float(diff.mean()), "ci_low": float(low), "ci_high": float(high),
            "significant": bool(low > 0)}


def seed_rule(results: Sequence[Mapping], required: int = 2) -> bool:
    """Design doc 11: a change counts when at least `required` seeds have a CI lower bound > 0."""
    return sum(bool(r["ci_low"] > 0) for r in results) >= required


def read_ranks(path: Path, key: str = "query_id") -> dict[str, Rank]:
    out = {}
    with open(path, encoding="utf-8") as stream:
        for line in stream:
            if line.strip():
                row = json.loads(line)
                out[str(row[key])] = None if row["rank"] is None else int(row["rank"])
    return out


def v2_reference_ranks(split: str = "val", *, allow_test: bool = False) -> dict[str, Rank]:
    """Frozen V2 per-user ranks from the shared bundle, keyed by user id."""
    if split == "test" and not allow_test:
        raise PermissionError("V2 test ranks are reserved for the frozen V3 evaluation (WS9)")
    root = paths.shared_root()
    if root is None:
        raise FileNotFoundError("Shared bundle not found; set MMRR_SHARED_ROOT")
    name = "val_frozen_v2" if split == "val" else "test_only_frozen_v2"
    return read_ranks(root / "seed_outputs" / "v2_reference" / name / "ranks.jsonl", key="user")


def by_user(ranks_by_query: Mapping[str, Rank]) -> dict[str, Rank]:
    """Holdout query ids are ``user__end``; one query per user, so this aligns with V2 files."""
    return {qid.split("__")[0]: rank for qid, rank in ranks_by_query.items()}


MetricFn = Callable[[Sequence[Rank], int], float]
