"""cf route: V2 co-visitation + ordered transition over the most recent history (0.8 decay per step).

Both sub-routes take ``depth x k`` items and are fused with V2's reciprocal-rank weights
(covisit 1, transition 2, constant 60); the route score is the fused value.
"""
from __future__ import annotations

from mmrr.v3.retrieval.base import RouteOutput


class CFRoute:
    name = "cf"

    def __init__(self, recent: int = 5, decay: float = 0.8, weights=None, depth: float = 2.0, constant: int = 60):
        self.recent = recent
        self.decay = decay
        self.weights = dict(weights or {"covisit": 1.0, "transition": 2.0})
        self.depth = depth
        self.constant = constant

    def retrieve(self, batch, k: int) -> RouteOutput:
        graph = batch.assets.graph
        depth = max(k, int(round(self.depth * k)))
        subs = {edge: graph.retrieve(batch.positions, edge, depth, self.recent, self.decay, batch.item_ids)
                for edge in self.weights}
        out = []
        for row in range(len(batch)):
            fused: dict[int, float] = {}
            for edge, weight in self.weights.items():
                for rank, (item, _) in enumerate(subs[edge][row], 1):
                    fused[item] = fused.get(item, 0.0) + weight / (self.constant + rank)
            ranked = sorted(fused.items(), key=lambda kv: (-kv[1], kv[0]))[:k]
            out.append([(int(i), float(s)) for i, s in ranked])
        return out
