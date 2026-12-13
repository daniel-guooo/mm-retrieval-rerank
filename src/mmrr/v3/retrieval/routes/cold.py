"""cold route: low-frequency videos by content similarity to the history.

Only videos seen at most ``max_freq`` times in (fold) training. For every similarity source s (WS3 aligned
vectors of the request's fold, raw CLIP title / cover / fusion vectors, tf-idf hashtag vectors) the score is
``w_max * max_h cos_s(h, c) + w_last * cos_s(last, c)`` over the last ``history`` watched items; sources are
summed with their weights. Watched items are excluded.
"""
from __future__ import annotations

import numpy as np

from mmrr.v3.retrieval.base import RouteOutput, top_positions


class ColdRoute:
    name = "cold"

    def __init__(self, max_freq: int = 10, w_max: float = 0.75, w_last: float = 0.25, history: int = 50,
                 sources: dict | None = None):
        self.max_freq = max_freq
        self.w_max = w_max
        self.w_last = w_last
        self.history = history
        self.sources = dict(sources or {"aligned_v1": 1.0})
        self._pool = None

    def pool(self, items):
        key = (id(items.train_freq), id(items.vectors), tuple(id(v) for v in items.sources.values()))
        if self._pool is None or self._pool[0] != key:
            import torch

            positions = np.flatnonzero(items.train_freq <= self.max_freq)
            index = np.full(len(items.item_ids), -1, dtype=np.int64)
            index[positions] = np.arange(len(positions))
            mats = {name: (np.ascontiguousarray(items.source(name), dtype=np.float32),
                           torch.from_numpy(np.ascontiguousarray(items.source(name)[positions].T, dtype=np.float32)))
                    for name, weight in self.sources.items() if weight}
            self._pool = (key, positions, mats, index)
        return self._pool[1], self._pool[2]

    def retrieve(self, batch, k: int) -> RouteOutput:
        import torch

        items = batch.assets.items
        positions, mats = self.pool(items)
        index = self._pool[3]
        ids = items.item_ids
        out = []
        for history in batch.positions:
            if not len(history) or not len(positions):
                out.append([])
                continue
            tail = history[-self.history:]
            scores = np.zeros(len(positions), dtype=np.float32)
            for name, (full, matrix) in mats.items():
                sims = torch.mm(torch.from_numpy(full[tail]), matrix).numpy()      # (L, Nc)
                scores += self.sources[name] * (self.w_max * sims.max(axis=0) + self.w_last * sims[-1])
            seen = index[history]
            scores[seen[seen >= 0]] = -np.inf
            top = top_positions(scores, k)
            out.append([(int(ids[positions[t]]), float(scores[t])) for t in top])
        return out
