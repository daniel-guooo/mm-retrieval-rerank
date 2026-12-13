"""Ablation / fallback routes (design doc 7.1): V2's CLIP content route and the V2 two-tower route."""
from __future__ import annotations

import numpy as np

from mmrr.v3.retrieval.base import RouteOutput, top_positions


class ClipRoute:
    """V2 content route on raw CLIP fusion vectors: 0.75 max + 0.25 last similarity over the full catalog."""
    name = "clip"

    def __init__(self, history: int = 5, w_max: float = 0.75, w_last: float = 0.25):
        self.history, self.w_max, self.w_last = history, w_max, w_last

    def retrieve(self, batch, k: int) -> RouteOutput:
        vectors = batch.assets.items.clip
        if vectors is None:
            raise ValueError("clip route needs ItemFeatures.clip (load with with_clip=True)")
        ids = batch.item_ids
        out = []
        for history in batch.positions:
            if not len(history):
                out.append([])
                continue
            sims = vectors[history[-self.history:]] @ vectors.T
            scores = self.w_max * sims.max(axis=0) + self.w_last * sims[-1]
            scores[history] = -np.inf
            out.append([(int(ids[p]), float(scores[p])) for p in top_positions(scores, k)])
        return out


class TwoTowerRoute:
    """V2 two-tower (history 5) exact retrieval; needs assets.extra['two_tower'] (fold-matched)."""
    name = "two_tower"

    def retrieve(self, batch, k: int) -> RouteOutput:
        tower = batch.assets.extra.get("two_tower")
        if tower is None:
            raise ValueError("two_tower route needs assets.extra['two_tower']")
        state = tower.encode(batch.histories)
        scores = tower.score_all(state)
        ids = batch.item_ids
        return [[(int(ids[p]), float(row[p])) for p in top_positions(row, k)] for row in scores]
