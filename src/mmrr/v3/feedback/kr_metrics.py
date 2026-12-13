"""Protocol C metrics on random-exposure logs (design doc 10.2): AUC, GAUC, XAUC, long-view NDCG@10 and
top-K label rates per user list, with a paired bootstrap over lists.

A "list" is one user's random-exposure impressions in the evaluated split (several days): the random
policy chose them, so re-ranking them by a model and reading the observed labels of the top items is an
unbiased offline estimate of what the ranking would surface.
"""
from __future__ import annotations

import numpy as np
import pandas as pd
from sklearn.metrics import roc_auc_score


def auc(labels, scores) -> float | None:
    y = np.asarray(labels)
    if y.min() == y.max():
        return None
    return float(roc_auc_score(y, np.asarray(scores, dtype=np.float64)))


def group_ids(groups) -> np.ndarray:
    return pd.factorize(pd.Series(np.asarray(groups)), sort=False)[0]


def gauc(labels, scores, groups) -> float | None:
    """Impression-weighted mean of per-user AUC over users with both classes (ties count 1/2)."""
    frame = pd.DataFrame({"y": np.asarray(labels, dtype=np.int64), "s": np.asarray(scores, dtype=np.float64),
                          "g": group_ids(groups)})
    frame["r"] = frame.groupby("g")["s"].rank(method="average")
    agg = frame.groupby("g").agg(n=("y", "size"), pos=("y", "sum"))
    agg["rank_pos"] = frame[frame["y"] == 1].groupby("g")["r"].sum()
    agg = agg[(agg["pos"] > 0) & (agg["pos"] < agg["n"])]
    if not len(agg):
        return None
    neg = agg["n"] - agg["pos"]
    per_user = (agg["rank_pos"] - agg["pos"] * (agg["pos"] + 1) / 2) / (agg["pos"] * neg)
    return float(np.average(per_user, weights=agg["n"]))


def xauc(actual, predicted, groups, seed: int = 2025, rounds: int = 4) -> float | None:
    """Watch-time XAUC (D2Q): probability that two impressions of the same user are ordered by the
    prediction as by the observed watch time. Pairs: every row with ``rounds`` random partners from its
    user (pairs with equal observed time skipped, prediction ties count 1/2)."""
    a = np.asarray(actual, dtype=np.float64)
    p = np.asarray(predicted, dtype=np.float64)
    g = group_ids(groups)
    order = np.argsort(g, kind="stable")
    g_sorted = g[order]
    starts = np.searchsorted(g_sorted, g_sorted, side="left")
    ends = np.searchsorted(g_sorted, g_sorted, side="right")
    sizes = ends - starts
    rng = np.random.default_rng(seed)
    concordant = total = 0.0
    for _ in range(rounds):
        partner = order[starts + (rng.random(len(order)) * sizes).astype(np.int64)]
        i = order
        da, dp = a[i] - a[partner], p[i] - p[partner]
        valid = da != 0
        if not valid.any():
            continue
        agree = np.sign(da[valid]) == np.sign(dp[valid])
        tie = dp[valid] == 0
        concordant += float(agree.sum() + 0.5 * tie.sum())
        total += float(valid.sum())
    return concordant / total if total else None


def _sorted_lists(scores, groups, tiebreak) -> tuple[np.ndarray, np.ndarray, np.ndarray]:
    """Row order by (group, score desc, tiebreak asc) and each row's 0-based position in its list."""
    g = group_ids(groups)
    order = np.lexsort((np.asarray(tiebreak), -np.asarray(scores, dtype=np.float64), g))
    gs = g[order]
    first = np.r_[0, np.flatnonzero(np.diff(gs)) + 1]
    sizes = np.diff(np.r_[first, len(gs)])
    position = np.arange(len(gs)) - np.repeat(first, sizes)
    return order, gs, position


def ndcg_lists(relevance, scores, groups, tiebreak, k: int = 10) -> pd.Series:
    """Per-list NDCG@k (binary relevance) for lists with at least one relevant item; indexed by list id."""
    rel = np.asarray(relevance, dtype=np.float64)
    order, gs, position = _sorted_lists(scores, groups, tiebreak)
    discount = np.where(position < k, 1.0 / np.log2(position + 2), 0.0)
    dcg = pd.Series(rel[order] * discount).groupby(gs).sum()
    n_rel = pd.Series(rel[order]).groupby(gs).sum()
    ideal_disc = np.cumsum(1.0 / np.log2(np.arange(k) + 2))
    idcg = n_rel.clip(upper=k).astype(int).map(lambda m: ideal_disc[m - 1] if m > 0 else 0.0)
    keep = n_rel > 0
    return (dcg[keep] / idcg[keep]).astype(float)


def topk_lists(values: dict[str, np.ndarray], scores, groups, tiebreak, k: int, min_size: int) -> pd.DataFrame:
    """Per-list mean of each value over the top-k rows by score, for lists with >= min_size rows."""
    order, gs, position = _sorted_lists(scores, groups, tiebreak)
    sizes = pd.Series(gs).value_counts()
    eligible = set(sizes[sizes >= min_size].index)
    top = (position < k) & np.isin(gs, list(eligible))
    frame = pd.DataFrame({name: np.asarray(v, dtype=np.float64)[order][top] for name, v in values.items()})
    frame["list"] = gs[top]
    return frame.groupby("list").mean()


def bootstrap_lists(diff: pd.Series | np.ndarray, samples: int = 2000, seed: int = 2025, alpha: float = 0.05) -> dict:
    """Percentile bootstrap of the mean of per-list differences (paired by list)."""
    d = np.asarray(diff, dtype=np.float64)
    d = d[np.isfinite(d)]
    rng = np.random.default_rng(seed)
    boot = d[rng.integers(0, len(d), size=(samples, len(d)))].mean(axis=1)
    low, high = np.quantile(boot, [alpha / 2, 1 - alpha / 2])
    return {"n_lists": int(len(d)), "diff": float(d.mean()), "ci_low": float(low), "ci_high": float(high),
            "significant": bool(low > 0 or high < 0)}
