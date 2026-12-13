"""seq route: the user model's short vector against the whole catalog (exact dot product, history excluded)."""
from __future__ import annotations

from mmrr.v3.retrieval.base import RouteOutput


class SeqRoute:
    name = "seq"

    def retrieve(self, batch, k: int) -> RouteOutput:
        scores = batch.user_scores()
        ids = batch.item_ids
        return [[(int(ids[p]), float(scores[row, p])) for p in positions]
                for row, positions in enumerate(batch.seq_top(k))]
