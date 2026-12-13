"""Accuracy and beyond-accuracy metrics of top-k lists (design doc 11.1).

- coverage@k: distinct items over all lists / catalog size;
- ILD@k: mean pairwise (1 - cosine) of WS3 aligned vectors inside a list, averaged over lists;
- mean_pairwise_cos@k: 1 - ILD@k, reported for readability;
- cluster_entropy@k: Shannon entropy (bits) of first-level semantic ids inside a list, averaged;
- lowfreq_share@k: share of list slots taken by items with train frequency <= threshold;
- novelty@k: mean -log2 of the item's smoothed training popularity;
- exposure_gini@k: Gini coefficient of how often catalog items appear in the lists;
- lowfreq_HR@10: HR@10 over queries whose target has train frequency <= threshold.
"""
from __future__ import annotations

import math
from collections import Counter
from typing import Mapping, Sequence

import numpy as np

from mmrr.v3.eval import metrics as rank_metrics
from mmrr.v3.slate.items import SlateItems


def list_stats(items: SlateItems, lists: Sequence[Sequence[int]], k: int = 10, lowfreq: int = 10) -> dict:
    total = int(items.train_freq.sum())
    n_catalog = len(items)
    ild, entropy, lowshare, novelty = [], [], [], []
    exposure: Counter = Counter()
    for values in lists:
        head = list(values)[:k]
        if not head:
            continue
        exposure.update(head)
        rows = items.rows(head)
        vectors = items.vec(rows)
        known = rows < n_catalog
        if known.sum() >= 2:
            v = vectors[known].astype(np.float64)
            sims = v @ v.T
            upper = sims[np.triu_indices(len(v), 1)]
            ild.append(float(1.0 - upper.mean()))
        clusters = [int(c) for c in items.l1(rows) if c >= 0]
        if clusters:
            counts = np.array(list(Counter(clusters).values()), dtype=np.float64)
            p = counts / counts.sum()
            entropy.append(float(-(p * np.log2(p)).sum()))
        freq = items.freq(rows)
        lowshare.append(float(np.mean(freq <= lowfreq)))
        novelty.append(float(np.mean(-np.log2((freq + 1.0) / (total + n_catalog)))))
    counts = np.array([exposure.get(int(i), 0) for i in items.item_ids], dtype=np.float64)
    return {f"coverage@{k}": len(exposure) / n_catalog,
            f"ILD@{k}": float(np.mean(ild)) if ild else None,
            f"mean_pairwise_cos@{k}": float(1.0 - np.mean(ild)) if ild else None,
            f"cluster_entropy@{k}": float(np.mean(entropy)) if entropy else None,
            f"lowfreq_share@{k}": float(np.mean(lowshare)) if lowshare else None,
            f"novelty@{k}": float(np.mean(novelty)) if novelty else None,
            f"exposure_gini@{k}": gini(counts)}


def gini(values: np.ndarray) -> float:
    values = np.sort(np.asarray(values, dtype=np.float64))
    if values.sum() <= 0:
        return 0.0
    n = len(values)
    cumulative = np.cumsum(values)
    return float((n + 1 - 2 * (cumulative / cumulative[-1]).sum()) / n)


def accuracy(ranks: Sequence[int | None], targets: Sequence[int], items: SlateItems, lowfreq: int = 10) -> dict:
    out = rank_metrics.summarize(list(ranks))
    freq = items.freq(items.rows(list(targets)))
    low = [r for r, f in zip(ranks, freq) if f <= lowfreq]
    out["lowfreq_HR@10"] = rank_metrics.hr(low, 10) if low else None
    out["lowfreq_NDCG@10"] = rank_metrics.ndcg(low, 10) if low else None
    out["n_lowfreq_queries"] = len(low)
    return out


def evaluate(items: SlateItems, lists: Sequence[Sequence[int]], ranks: Sequence[int | None], targets: Sequence[int],
             k: int = 10, lowfreq: int = 10) -> dict:
    return {**accuracy(ranks, targets, items, lowfreq), **list_stats(items, lists, k, lowfreq),
            "n_queries": len(ranks)}


def compare(before: Mapping[str, int | None], after: Mapping[str, int | None], metric: str = "NDCG@10",
            samples: int = 2000, seed: int = 2025) -> dict:
    return rank_metrics.paired_bootstrap(before, after, metric, samples, seed)


def finite(value):
    return None if value is None or (isinstance(value, float) and not math.isfinite(value)) else value
