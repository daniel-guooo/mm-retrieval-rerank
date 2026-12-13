"""Retrieval diagnostics on a set of requests with known targets (design doc 7.2, 7.4, 11.1).

Everything is computed from the raw route outputs, so leave-one-route-out pools are exact re-merges
(including the seq top-up) rather than approximations.
"""
from __future__ import annotations

from collections import defaultdict
from typing import Mapping, Sequence

import numpy as np

from mmrr.v3.retrieval.base import CandidatePool, merge

FREQ_GROUPS = (("0", 0, 0), ("1-10", 1, 10), ("11-100", 11, 100), ("101+", 101, None))


def freq_group(freq: int) -> str:
    for name, low, high in FREQ_GROUPS:
        if freq >= low and (high is None or freq <= high):
            return name
    raise ValueError(freq)


class RetrievalStats:
    """Accumulates per-request facts batch by batch; ``summary()`` returns the metrics dict."""

    def __init__(self, quotas: Mapping[str, int], budget: int, freq_lookup, seq_cutoffs=(100, 200, 300, 400, 650),
                 pool_cutoffs=(100, 200, 400), leave_one_out: bool = True, constant: int = 60,
                 weights: Mapping[str, float] | None = None):
        self.quotas = dict(quotas)
        self.budget = budget
        self.freq_lookup = freq_lookup
        self.seq_cutoffs = seq_cutoffs
        self.pool_cutoffs = pool_cutoffs
        self.leave_one_out = leave_one_out
        self.constant = constant
        self.weights = dict(weights or {})
        self.rows: list[dict] = []

    def add(self, targets: Sequence[int], outputs: Mapping[str, list], pools: Sequence[CandidatePool]) -> None:
        names = [n for n in self.quotas if n in outputs]
        loo = {}
        if self.leave_one_out:
            for drop in names:
                quotas = {n: q for n, q in self.quotas.items() if n != drop and n in outputs}
                fill = "seq" if drop != "seq" else "__none__"
                kept = {n: outputs[n] for n in quotas}
                if drop == "seq":
                    loo[drop] = merge(kept, quotas, self.budget, fill, self.constant, self.weights)
                else:
                    loo[drop] = merge({**kept, "seq": outputs["seq"]}, quotas, self.budget, fill, self.constant, self.weights)
        for i, (target, pool) in enumerate(zip(targets, pools)):
            target = int(target)
            lists = {n: [item for item, _ in outputs[n][i][:self.quotas[n]]] for n in names}
            seq_full = [item for item, _ in outputs["seq"][i]] if "seq" in outputs else []
            seq_set = set(lists.get("seq", []))
            row = {
                "target": target,
                "freq_group": freq_group(int(self.freq_lookup(target))),
                "pool_size": len(pool),
                "pool_rank": pool.rank_of(target),
                "seq_rank": (seq_full.index(target) + 1) if target in seq_full else None,
                "hits": {n: target in lists[n] for n in names},
                "overlap": {n: (len(set(lists[n]) & seq_set) / len(lists[n]) if lists[n] else None)
                            for n in names if n != "seq"},
                "lengths": {n: len(lists[n]) for n in names},
                "counts": dict(pool.counts),
                "fill_hit": bool(pool.rank_of(target) and pool.source_index[pool.rank_of(target) - 1] < 0),
                "loo": {n: loo[n][i].rank_of(target) is not None for n in loo},
            }
            self.rows.append(row)

    def summary(self) -> dict:
        rows = self.rows
        n = len(rows)
        if not n:
            return {"n_queries": 0}
        names = list(rows[0]["hits"])
        pool_hit = np.array([r["pool_rank"] is not None for r in rows])
        sizes = np.array([r["pool_size"] for r in rows])
        seq_rank = [r["seq_rank"] for r in rows]
        out = {
            "n_queries": n,
            "pool_size": {"mean": float(sizes.mean()), "min": int(sizes.min()), "max": int(sizes.max()),
                          "p50": float(np.median(sizes))},
            "pool_recall": float(pool_hit.mean()),
            "pool_recall_rrf_order": {f"@{k}": float(np.mean([r["pool_rank"] is not None and r["pool_rank"] <= k
                                                               for r in rows])) for k in self.pool_cutoffs},
            "seq_recall": {f"@{k}": float(np.mean([s is not None and s <= k for s in seq_rank]))
                           for k in self.seq_cutoffs},
            "seq_recall_matched_pool_size": float(np.mean([s is not None and s <= r["pool_size"]
                                                           for s, r in zip(seq_rank, rows)])),
            "fill_hits": int(sum(r["fill_hit"] for r in rows)),
            "vs_seq@650": paired_vs_seq(pool_hit, np.array([s is not None and s <= 650 for s in seq_rank])),
        }
        routes = {}
        for name in names:
            hits = np.array([r["hits"][name] for r in rows])
            others = [m for m in names if m != name]
            exclusive = np.array([r["hits"][name] and not any(r["hits"][m] for m in others) for r in rows])
            entry = {
                "quota": self.quotas[name],
                "mean_len": float(np.mean([r["lengths"][name] for r in rows])),
                "recall_at_quota": float(hits.mean()),
                "hits": int(hits.sum()),
                "exclusive_hits": int(exclusive.sum()),
                "mean_added_to_pool": float(np.mean([r["counts"].get(name, 0) for r in rows])),
            }
            if name != "seq":
                values = [r["overlap"][name] for r in rows if r["overlap"].get(name) is not None]
                entry["overlap_with_seq"] = float(np.mean(values)) if values else None
            if rows[0]["loo"]:
                loo = float(np.mean([r["loo"][name] for r in rows]))
                entry["pool_recall_without"] = loo
                entry["delta_without"] = loo - out["pool_recall"]
            routes[name] = entry
        out["routes"] = routes
        out["mean_fill"] = float(np.mean([r["counts"].get("fill", 0) for r in rows]))
        groups = defaultdict(list)
        for r in rows:
            groups[r["freq_group"]].append(r)
        out["by_target_freq"] = {
            name: {"n": len(g), "pool_recall": float(np.mean([r["pool_rank"] is not None for r in g])),
                   "seq_recall@650": float(np.mean([r["seq_rank"] is not None and r["seq_rank"] <= 650 for r in g])),
                   **{f"{m}_recall": float(np.mean([r["hits"][m] for r in g])) for m in names}}
            for name, g in sorted(groups.items())}
        return out


def paired_vs_seq(pool_hit: np.ndarray, seq_hit: np.ndarray) -> dict:
    """Discordant queries between the merged pool and seq@650, with an exact McNemar (binomial) p-value."""
    from scipy.stats import binomtest

    pool_only = int((pool_hit & ~seq_hit).sum())
    seq_only = int((seq_hit & ~pool_hit).sum())
    n = pool_only + seq_only
    p = float(binomtest(pool_only, n, 0.5).pvalue) if n else 1.0
    return {"pool_only": pool_only, "seq_only": seq_only, "diff": float(pool_hit.mean() - seq_hit.mean()),
            "mcnemar_p": p}
