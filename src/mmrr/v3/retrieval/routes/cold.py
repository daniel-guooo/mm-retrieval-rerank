"""cold route: low-frequency videos by aligned content similarity to the history.

Only videos seen at most ``max_freq`` times in (fold) training; score =
``w_max * max_h cos(h, c) + w_last * cos(last, c)`` over the last ``history`` watched items (WS3
aligned vectors, fold-matched), watched items excluded.
"""
from __future__ import annotations

import numpy as np

from mmrr.v3.retrieval.base import RouteOutput, top_positions


class ColdRoute:
    name = "cold"

    def __init__(self, max_freq: int = 10, w_max: float = 0.75, w_last: float = 0.25, history: int = 50):
        self.max_freq = max_freq
        self.w_max = w_max
        self.w_last = w_last
        self.history = history
        self._pool = None

    def pool(self, items) -> tuple[np.ndarray, np.ndarray]:
        key = (id(items.train_freq), id(items.vectors))
        if self._pool is None or self._pool[0] != key:
            positions = np.flatnonzero(items.train_freq <= self.max_freq)
            self._pool = (key, positions, np.ascontiguousarray(items.vectors[positions].T))
        return self._pool[1], self._pool[2]

    def retrieve(self, batch, k: int) -> RouteOutput:
        items = batch.assets.items
        positions, matrix = self.pool(items)
        ids = items.item_ids
        out = []
        for history in batch.positions:
            if not len(history) or not len(positions):
                out.append([])
                continue
            tail = history[-self.history:]
            sims = items.vectors[tail] @ matrix                   # (L, Nc)
            scores = self.w_max * sims.max(axis=0) + self.w_last * sims[-1]
            watched = np.isin(positions, history)
            scores[watched] = -np.inf
            top = top_positions(scores, k)
            out.append([(int(ids[positions[t]]), float(scores[t])) for t in top])
        return out
