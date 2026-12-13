"""explore route: rarely seen videos (train frequency <= ``max_freq``) inside the user's own
first-level clusters, ranked by the user score (watched items excluded)."""
from __future__ import annotations

import numpy as np

from mmrr.v3.retrieval.base import RouteOutput, top_positions


class ExploreRoute:
    name = "explore"

    def __init__(self, max_freq: int = 5, level: int = 0):
        self.max_freq = max_freq
        self.level = level

    def retrieve(self, batch, k: int) -> RouteOutput:
        items = batch.assets.items
        column = items.codes[:, self.level]
        rare = items.train_freq <= self.max_freq
        scores = batch.user_scores()
        ids = items.item_ids
        out = []
        for row, history in enumerate(batch.positions):
            if not len(history):
                out.append([])
                continue
            cand = np.flatnonzero(rare & np.isin(column, np.unique(column[history])))
            top = top_positions(scores[row, cand], k)
            out.append([(int(ids[cand[t]]), float(scores[row, cand[t]])) for t in top])
        return out
