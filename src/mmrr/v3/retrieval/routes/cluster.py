"""cluster route: interest clusters the seq route under-serves (Trinity-style).

For each request: the share of every first-level semantic-ID cluster in the full history versus its
share in seq's top ``seq_window``. Clusters with ``seq_share < deficit_ratio * history_share`` get the
route's places in proportion to the gap (at most ``max_clusters``); inside a cluster items are ranked
by the user score, skipping watched items and seq's top window. Without such clusters the places go to
the history's own clusters by share. Route score = user score.
"""
from __future__ import annotations

import numpy as np

from mmrr.v3.retrieval.base import RouteOutput, top_positions


def allocate(weights: np.ndarray, total: int) -> np.ndarray:
    """Largest-remainder split of ``total`` places in proportion to ``weights``."""
    if total <= 0 or weights.sum() <= 0:
        return np.zeros(len(weights), dtype=np.int64)
    raw = weights / weights.sum() * total
    base = np.floor(raw).astype(np.int64)
    rest = total - base.sum()
    order = np.lexsort((np.arange(len(raw)), -(raw - base)))
    base[order[:rest]] += 1
    return base


class ClusterRoute:
    name = "cluster"

    def __init__(self, level: int = 0, seq_window: int = 300, deficit_ratio: float = 0.5, max_clusters: int = 8):
        self.level = level
        self.seq_window = seq_window
        self.deficit_ratio = deficit_ratio
        self.max_clusters = max_clusters
        self._members = None

    def members(self, codes: np.ndarray) -> dict[int, np.ndarray]:
        key = id(codes)
        if self._members is None or self._members[0] != key:
            column = codes[:, self.level]
            order = np.argsort(column, kind="stable")
            values, starts = np.unique(column[order], return_index=True)
            groups = np.split(order, starts[1:])
            self._members = (key, {int(v): g for v, g in zip(values, groups)})
        return self._members[1]

    def plan(self, history_clusters: np.ndarray, seq_clusters: np.ndarray, k: int):
        values, counts = np.unique(history_clusters, return_counts=True)
        h_share = counts / counts.sum()
        s_counts = np.array([(seq_clusters == v).sum() for v in values])
        s_share = s_counts / max(len(seq_clusters), 1)
        gap = h_share - s_share
        deficit = (s_share < self.deficit_ratio * h_share) & (gap > 0)
        if deficit.any():
            chosen, weight = values[deficit], gap[deficit]
        else:
            chosen, weight = values, h_share.astype(float)
        order = np.lexsort((chosen, -weight))[:self.max_clusters]
        return chosen[order], allocate(weight[order], k)

    def retrieve(self, batch, k: int) -> RouteOutput:
        codes = batch.assets.items.codes
        members = self.members(codes)
        column = codes[:, self.level]
        scores = batch.user_scores()
        ids = batch.item_ids
        seq = batch.seq_top(self.seq_window)
        out = []
        for row, history in enumerate(batch.positions):
            if not len(history) or k <= 0:
                out.append([])
                continue
            clusters, places = self.plan(column[history], column[seq[row]], k)
            blocked = np.zeros(len(ids), dtype=bool)
            blocked[seq[row]] = True
            picked: list[int] = []
            spill = 0
            for cluster, n in zip(clusters, places):
                cand = members.get(int(cluster), np.zeros(0, dtype=np.int64))
                cand = cand[~blocked[cand]]
                top = top_positions(scores[row, cand], int(n) + spill)
                spill = int(n) + spill - len(top)
                picked.extend(int(p) for p in cand[top])
            picked = sorted(set(picked), key=lambda p: (-scores[row, p], p))[:k]
            out.append([(int(ids[p]), float(scores[row, p])) for p in picked])
        return out
