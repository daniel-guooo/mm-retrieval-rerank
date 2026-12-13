"""A batch of retrieval requests: the user state (encoded once) plus scores shared by several routes."""
from __future__ import annotations

from typing import Sequence

import numpy as np

from mmrr.v3.retrieval.assets import FoldAssets


class RetrievalBatch:
    def __init__(self, assets: FoldAssets, histories: Sequence[Sequence[int]], state=None):
        self.assets = assets
        self.histories = [[int(i) for i in h] for h in histories]
        self.positions = [assets.positions(h) for h in self.histories]
        self.positions = [p[p >= 0] for p in self.positions]
        self.state = state if state is not None else assets.backend.encode(self.histories)
        self._cache: dict = {}

    def __len__(self) -> int:
        return len(self.histories)

    @property
    def item_ids(self) -> np.ndarray:
        return self.assets.items.item_ids

    def user_scores(self) -> np.ndarray:
        """(B, N) short-vector scores, watched items -inf (seq, cluster and explore share it)."""
        if "user" not in self._cache:
            self._cache["user"] = self.assets.backend.score_all(self.state)
        return self._cache["user"]

    def interest_scores(self) -> np.ndarray:
        if "interests" not in self._cache:
            self._cache["interests"] = self.assets.backend.score_interests(self.state)
        return self._cache["interests"]

    def seq_top(self, k: int) -> list[np.ndarray]:
        """Positions of each request's top-k by user score (cached for the cluster route)."""
        key = ("seq_top", k)
        if key not in self._cache:
            deeper = [c[1] for c in self._cache if isinstance(c, tuple) and c[0] == "seq_top" and c[1] >= k]
            if deeper:
                self._cache[key] = [p[:k] for p in self._cache[("seq_top", min(deeper))]]
            else:
                from mmrr.v3.retrieval.base import top_positions_batch

                self._cache[key] = top_positions_batch(self.user_scores(), k)
        return self._cache[key]
