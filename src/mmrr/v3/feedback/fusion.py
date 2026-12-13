"""Multi-objective score fusion on random-exposure lists (design doc 10.2).

final = sum_k w_k * f(p_k) over long_view, like, watch (predicted D2Q percentile) and hate (negative
weight). ``f``: ``rank`` = percentile rank of p_k within the user's list (scale free, the usual choice
when heads are calibrated differently), ``log`` = log(p_k), ``linear`` = p_k.

Each weight vector is scored on validation lists by the top-K rates of the observed labels; the
satisfaction proxy is long_view@K + like@K - hate@K. The Pareto front keeps the weight vectors no other
vector beats on every objective (long_view, like, watch percentile: higher; hate: lower).
"""
from __future__ import annotations

import itertools
from typing import Mapping

import numpy as np
import pandas as pd

from mmrr.v3.feedback import kr_metrics as KM

COMPONENTS = ("long_view", "like", "watch", "hate")
OBJECTIVES = {"long_view": 1, "like": 1, "watch_pct": 1, "hate": -1}   # direction: +1 maximise, -1 minimise


def transform(frame: pd.DataFrame, kind: str) -> dict[str, np.ndarray]:
    out = {}
    for name in COMPONENTS:
        p = frame[f"p_{name}"].to_numpy(np.float64)
        if kind == "rank":
            out[name] = pd.Series(p).groupby(frame["user"].to_numpy()).rank(pct=True, method="average").to_numpy()
        elif kind == "log":
            out[name] = np.log(np.clip(p, 1e-6, 1.0))
        else:
            out[name] = p
    return out


def fused(parts: Mapping[str, np.ndarray], weights: Mapping[str, float]) -> np.ndarray:
    total = np.zeros(len(next(iter(parts.values()))))
    for name in COMPONENTS:
        if weights.get(name, 0.0):
            total = total + weights[name] * parts[name]
    return total


def label_values(frame: pd.DataFrame) -> dict[str, np.ndarray]:
    watch = frame["watch_pct"].to_numpy(np.float64)
    return {"long_view": frame["long_view"].to_numpy(np.float64), "like": frame["like"].to_numpy(np.float64),
            "hate": frame["hate"].to_numpy(np.float64), "click": frame["click"].to_numpy(np.float64),
            "watch_pct": np.where(np.isfinite(watch), watch, 0.0),
            "play_s": frame["play_time_ms"].to_numpy(np.float64) / 1000.0}


def list_metrics(frame: pd.DataFrame, scores: np.ndarray, k: int, min_size: int) -> pd.DataFrame:
    """Per-list top-k label rates plus long-view NDCG@10 (lists without a long view get NaN)."""
    users, tiebreak = frame["user"].to_numpy(), frame["item_id"].to_numpy()
    top = KM.topk_lists(label_values(frame), scores, users, tiebreak, k, min_size)
    ndcg = KM.ndcg_lists(frame["long_view"].to_numpy(), scores, users, tiebreak, 10)
    top["ndcg10_long_view"] = ndcg.reindex(top.index)
    top["satisfaction"] = top["long_view"] + top["like"] - top["hate"]
    return top


def summary(per_list: pd.DataFrame) -> dict:
    return {c: float(per_list[c].mean()) for c in per_list.columns}


def grid_search(frame: pd.DataFrame, grid: Mapping[str, list[float]], kind: str, k: int, min_size: int,
                extra: Mapping[str, Mapping[str, float]] | None = None) -> pd.DataFrame:
    """Score every weight vector of the grid (plus named ``extra`` vectors) on the frame's lists."""
    parts = transform(frame, kind)
    rows = []
    combos = [dict(zip(COMPONENTS, values)) for values in itertools.product(*(grid[c] for c in COMPONENTS))]
    named = [(name, dict(w)) for name, w in (extra or {}).items()]
    for name, weights in [(None, w) for w in combos] + named:
        if not any(weights.get(c, 0.0) for c in COMPONENTS):
            continue
        result = summary(list_metrics(frame, fused(parts, weights), k, min_size))
        rows.append({"name": name or "", **{f"w_{c}": float(weights.get(c, 0.0)) for c in COMPONENTS}, **result})
    return pd.DataFrame(rows)


def pareto_front(table: pd.DataFrame, objectives: Mapping[str, int] = OBJECTIVES) -> np.ndarray:
    """Boolean mask of non-dominated rows (directions: +1 maximise, -1 minimise)."""
    values = np.stack([table[c].to_numpy(np.float64) * d for c, d in objectives.items()], 1)
    n = len(values)
    keep = np.ones(n, dtype=bool)
    for i in range(n):
        if not keep[i]:
            continue
        dominated = np.all(values >= values[i], axis=1) & np.any(values > values[i], axis=1)
        if dominated.any():
            keep[i] = False
    return keep


def pareto_2d(table: pd.DataFrame, x: str, y: str, dx: int = 1, dy: int = 1) -> pd.DataFrame:
    mask = pareto_front(table, {x: dx, y: dy})
    return table[mask].sort_values(x)


def svg_scatter(table: pd.DataFrame, x: str, y: str, front: pd.DataFrame, title: str, marks: Mapping | None = None,
                width: int = 520, height: int = 360) -> str:
    """A small dependency-free SVG scatter of all weight vectors with the 2-D Pareto front as a line."""
    pad = 56
    xs, ys = table[x].to_numpy(float), table[y].to_numpy(float)
    x0, x1 = float(xs.min()), float(xs.max())
    y0, y1 = float(ys.min()), float(ys.max())
    x1, y1 = (x1 if x1 > x0 else x0 + 1e-9), (y1 if y1 > y0 else y0 + 1e-9)

    def px(v):
        return pad + (v - x0) / (x1 - x0) * (width - 2 * pad)

    def py(v):
        return height - pad - (v - y0) / (y1 - y0) * (height - 2 * pad)

    parts = [f'<svg xmlns="http://www.w3.org/2000/svg" width="{width}" height="{height}" '
             f'font-family="sans-serif" font-size="11">',
             f'<rect width="{width}" height="{height}" fill="white"/>',
             f'<text x="{width / 2}" y="18" text-anchor="middle" font-size="13">{title}</text>',
             f'<line x1="{pad}" y1="{height - pad}" x2="{width - pad}" y2="{height - pad}" stroke="#444"/>',
             f'<line x1="{pad}" y1="{pad}" x2="{pad}" y2="{height - pad}" stroke="#444"/>',
             f'<text x="{width / 2}" y="{height - 16}" text-anchor="middle">{x}</text>',
             f'<text x="16" y="{height / 2}" text-anchor="middle" transform="rotate(-90 16 {height / 2})">{y}</text>']
    for v in np.linspace(x0, x1, 5):
        parts.append(f'<text x="{px(v):.1f}" y="{height - pad + 14}" text-anchor="middle">{v:.4f}</text>')
    for v in np.linspace(y0, y1, 5):
        parts.append(f'<text x="{pad - 4}" y="{py(v) + 4:.1f}" text-anchor="end">{v:.4f}</text>')
    for a, b in zip(xs, ys):
        parts.append(f'<circle cx="{px(a):.1f}" cy="{py(b):.1f}" r="2" fill="#9db4d6"/>')
    pts = " ".join(f"{px(a):.1f},{py(b):.1f}" for a, b in zip(front[x], front[y]))
    parts.append(f'<polyline points="{pts}" fill="none" stroke="#1f4e9c" stroke-width="2"/>')
    for label, (a, b, color) in (marks or {}).items():
        parts.append(f'<circle cx="{px(a):.1f}" cy="{py(b):.1f}" r="5" fill="{color}"/>')
        parts.append(f'<text x="{px(a) + 7:.1f}" y="{py(b) - 6:.1f}" fill="{color}">{label}</text>')
    parts.append("</svg>")
    return "\n".join(parts)
