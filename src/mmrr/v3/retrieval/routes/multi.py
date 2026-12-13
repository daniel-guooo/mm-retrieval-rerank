"""multi route: each of the K interest vectors takes its own top ``per_interest`` (MIND-style).

Interest vectors come from the user model's interest head, or (``source='clusters'``, or ``auto`` when the
head has fewer than two interests) from the history's K largest first-level semantic-ID clusters.
The K lists are interleaved by rank (rank 1 of every interest, then rank 2, ...), duplicates dropped,
so a request yields at most K x per_interest items; the route score is the best interest's score.
"""
from __future__ import annotations

import numpy as np

from mmrr.v3.retrieval.base import RouteOutput, top_positions_batch


class MultiRoute:
    name = "multi"

    def __init__(self, per_interest: int = 40, source: str = "auto", interests: int = 4):
        self.per_interest = per_interest
        self.source = source
        self.interests = interests

    def retrieve(self, batch, k: int) -> RouteOutput:
        scores = batch.interest_scores(self.source, self.interests)          # (B, K, N)
        ids = batch.item_ids
        out = []
        for row in range(scores.shape[0]):
            lists = top_positions_batch(scores[row], self.per_interest)
            width = max((len(x) for x in lists), default=0)
            grid = np.full((len(lists), width), -1, dtype=np.int64)
            for j, positions in enumerate(lists):
                grid[j, :len(positions)] = positions
            flat = grid.T.ravel()                      # rank-major interleave
            flat = flat[flat >= 0]
            _, first = np.unique(flat, return_index=True)
            merged = flat[np.sort(first)][:k]
            best = scores[row][:, merged].max(axis=0)
            out.append([(int(ids[p]), float(b)) for p, b in zip(merged, best)])
        return out
