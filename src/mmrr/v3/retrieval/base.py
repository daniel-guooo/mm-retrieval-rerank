"""Route protocol, candidate pools and the quota merge (design doc 4.3 and 7.2).

A route returns, for every request in a batch, a list of ``(item_id, score)`` sorted best first.
``merge`` takes each route's first ``quota`` items, removes duplicates and keeps every route's
score and rank for every pooled item (``None`` where the route did not recall it). When the union
is smaller than ``budget`` it is topped up with the following ``seq`` items (``fill``).
The pool is ordered by reciprocal rank fusion over the recalling routes (RRF, constant 60), so
its prefix is also the "prerank unavailable" fallback ordering of design doc 9.3.
"""
from __future__ import annotations

from dataclasses import dataclass, field
from typing import Mapping, Protocol, Sequence

import numpy as np

RouteOutput = list[list[tuple[int, float]]]
FILL = "fill"


class Route(Protocol):
    name: str

    def retrieve(self, batch, k: int) -> RouteOutput:  # batch: mmrr.v3.retrieval.batch.RetrievalBatch
        ...


@dataclass
class CandidatePool:
    """One request's merged candidates (arrays; ``route_scores`` / ``route_ranks`` give the contract dicts)."""
    item_array: np.ndarray                  # (P,) item ids, RRF order
    score_array: np.ndarray                 # (P,) fused RRF scores
    route_names: list[str]
    rank_matrix: np.ndarray                 # (R, P) 1-based route ranks, 0 = route did not recall the item
    score_matrix: np.ndarray                # (R, P) route scores, NaN = not recalled
    source_index: np.ndarray                # (P,) index into route_names of the first recalling route, -1 = fill
    counts: dict[str, int] = field(default_factory=dict)   # items each route added to the pool (sidecar)

    def __len__(self) -> int:
        return len(self.item_array)

    @property
    def items(self) -> list[int]:
        return self.item_array.tolist()

    @property
    def scores(self) -> list[float]:
        return self.score_array.tolist()

    @scores.setter
    def scores(self, values) -> None:
        values = np.asarray(values, dtype=np.float64)
        if values.shape != self.item_array.shape:
            raise ValueError("pool scores are not aligned with items")
        self.score_array = values

    @property
    def route_ranks(self) -> dict[str, list[int | None]]:
        return {name: [v or None for v in self.rank_matrix[r].tolist()] for r, name in enumerate(self.route_names)}

    @property
    def route_scores(self) -> dict[str, list[float | None]]:
        return {name: [None if v != v else v for v in self.score_matrix[r].tolist()]
                for r, name in enumerate(self.route_names)}

    @property
    def sources(self) -> list[list[str]]:
        """Routes that recalled each item (WS7 ``pool_sources`` convention); fill items are seq's."""
        recalled = self.rank_matrix > 0
        return [[name for r, name in enumerate(self.route_names) if recalled[r, i]] for i in range(len(self))]

    @property
    def primary_sources(self) -> list[str]:
        """First route in quota order that recalled each item, or ``fill`` (seq top-up beyond its quota)."""
        labels = np.array([*self.route_names, FILL], dtype=object)
        return labels[self.source_index].tolist()

    def subset(self, indices) -> "CandidatePool":
        idx = np.asarray(list(indices), dtype=np.int64)
        return CandidatePool(self.item_array[idx], self.score_array[idx], list(self.route_names),
                             self.rank_matrix[:, idx], self.score_matrix[:, idx], self.source_index[idx],
                             dict(self.counts))

    def rank_of(self, item: int) -> int | None:
        hit = np.flatnonzero(self.item_array == int(item))
        return int(hit[0]) + 1 if len(hit) else None


def rrf(ranks: Sequence[int | None], constant: int = 60) -> float:
    return float(sum(1.0 / (constant + r) for r in ranks if r is not None))


def merge_one(outputs: Mapping[str, list[tuple[int, float]]], quotas: Mapping[str, int], budget: int,
              fill_route: str = "seq", constant: int = 60,
              weights: Mapping[str, float] | None = None) -> CandidatePool:
    """One request: quota dedup + top-up from ``fill_route``; pool ordered by weighted RRF (weights default 1)."""
    names = [name for name in quotas if name in outputs]
    items_l, route_l, rank_l, score_l = [], [], [], []
    for r, name in enumerate(names):
        top = outputs[name][:quotas[name]]
        if not top:
            continue
        arr = np.asarray(top, dtype=np.float64).reshape(-1, 2)
        items_l.append(arr[:, 0].astype(np.int64))
        score_l.append(arr[:, 1])
        route_l.append(np.full(len(arr), r))
        rank_l.append(np.arange(1, len(arr) + 1))
    if items_l:
        all_items, all_routes = np.concatenate(items_l), np.concatenate(route_l)
        all_ranks, all_scores = np.concatenate(rank_l), np.concatenate(score_l)
    else:
        all_items = all_routes = all_ranks = np.zeros(0, dtype=np.int64)
        all_scores = np.zeros(0)
    uniq, first = np.unique(all_items, return_index=True)       # first = earliest route in quota order
    first_route = all_routes[first]
    counts = {name: int((first_route == r).sum()) for r, name in enumerate(names)}
    route_names = list(names)
    fill_items = np.zeros(0, dtype=np.int64)
    fill_ranks = np.zeros(0, dtype=np.int64)
    fill_scores = np.zeros(0)
    if len(uniq) < budget and fill_route in outputs:
        start = quotas.get(fill_route, 0)
        rest = outputs[fill_route][start:]
        if rest:
            arr = np.asarray(rest, dtype=np.float64).reshape(-1, 2)
            cand = arr[:, 0].astype(np.int64)
            fresh = ~np.isin(cand, uniq)
            take = np.flatnonzero(fresh)[:budget - len(uniq)]
            fill_items, fill_scores = cand[take], arr[take, 1]
            fill_ranks = take + start + 1
        if fill_route not in route_names:
            route_names.append(fill_route)
    counts[FILL] = int(len(fill_items))
    pool = np.concatenate([uniq, fill_items])
    n_pool, n_routes = len(pool), len(route_names)
    ranks = np.zeros((n_routes, n_pool), dtype=np.int64)
    scores = np.full((n_routes, n_pool), np.nan)
    col = np.searchsorted(uniq, all_items)
    ranks[all_routes, col] = all_ranks
    scores[all_routes, col] = all_scores
    if len(fill_items):
        f = route_names.index(fill_route)
        ranks[f, len(uniq):] = fill_ranks
        scores[f, len(uniq):] = fill_scores
    w = np.array([float((weights or {}).get(name, 1.0)) for name in route_names])[:, None]
    fused = (w * np.where(ranks > 0, 1.0 / (constant + np.maximum(ranks, 1)), 0.0)).sum(axis=0)
    order = np.lexsort((pool, -fused))
    pool, ranks, scores, fused = pool[order], ranks[:, order], scores[:, order], fused[order]
    source_idx = np.concatenate([first_route, np.full(len(fill_items), -1)])[order]
    return CandidatePool(pool, fused, route_names, ranks, scores, source_idx, counts)


def merge(outputs: Mapping[str, RouteOutput], quotas: Mapping[str, int], budget: int,
          fill_route: str = "seq", constant: int = 60,
          weights: Mapping[str, float] | None = None) -> list[CandidatePool]:
    """Design doc 4.3: per-request quota merge of route outputs (dict route -> per-request lists)."""
    sizes = {len(v) for v in outputs.values()}
    if len(sizes) > 1:
        raise ValueError(f"routes returned different batch sizes: {sizes}")
    n = sizes.pop() if sizes else 0
    return [merge_one({name: out[i] for name, out in outputs.items()}, quotas, budget, fill_route, constant, weights)
            for i in range(n)]


def top_items(scores: np.ndarray, k: int, labels: np.ndarray | None = None, positive: bool = False,
              candidates: np.ndarray | None = None) -> list[tuple[int, float]]:
    """Top-k ``(label, score)`` by score desc then position asc; -inf (and <= 0 if ``positive``) dropped.

    ``candidates`` restricts the search to those positions (still ordered by position on ties).
    ``labels`` maps positions to item ids (sorted ascending, so position order == id order).
    """
    if candidates is not None:
        candidates = np.asarray(candidates)
        sub = scores[candidates]
        chosen = top_positions(sub, k, positive)
        positions = candidates[chosen]
        values = sub[chosen]
    else:
        positions = top_positions(scores, k, positive)
        values = scores[positions]
    ids = positions if labels is None else labels[positions]
    return [(int(i), float(v)) for i, v in zip(ids, values)]


def top_positions(scores: np.ndarray, k: int, positive: bool = False) -> np.ndarray:
    valid = np.isfinite(scores) & (scores > 0) if positive else np.isfinite(scores)
    n_valid = int(valid.sum())
    k = min(k, n_valid)
    if k <= 0:
        return np.zeros(0, dtype=np.int64)
    work = np.where(valid, scores, -np.inf)
    if k < len(work):
        threshold = np.partition(work, len(work) - k)[len(work) - k]
        above = np.flatnonzero(work > threshold)
        ties = np.flatnonzero(work == threshold)[:k - len(above)]
        chosen = np.concatenate([above, ties])
    else:
        chosen = np.flatnonzero(valid)
    return chosen[np.lexsort((chosen, -work[chosen]))]


def top_positions_batch(scores: np.ndarray, k: int) -> list[np.ndarray]:
    """Row-wise ``top_positions`` for a 2-D array (finite scores only), exact on ties."""
    n = scores.shape[-1]
    if k >= n:
        return [top_positions(row, k) for row in scores]
    part = np.argpartition(-scores, k - 1, axis=-1)[..., :k]
    out = []
    for row, sel in zip(scores, part):
        values = row[sel]
        threshold = values.min()
        if not np.isfinite(threshold) or (row == threshold).sum() != (values == threshold).sum():
            out.append(top_positions(row, k))          # boundary tie or -inf: exact path
            continue
        out.append(sel[np.lexsort((sel, -values))])
    return out
