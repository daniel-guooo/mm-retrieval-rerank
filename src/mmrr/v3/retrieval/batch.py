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

    def interest_scores(self, source: str = "auto", k: int = 4) -> np.ndarray:
        """(B, K, N) interest scores, watched items -inf.

        ``model``: the user model's interest head. ``clusters``: K vectors built from the history (mean output
        embedding of the history items in each of the K largest first-level semantic-ID clusters). ``auto``:
        the head when it has at least two interests, else clusters.
        """
        key = ("interests", source, k)
        if key not in self._cache:
            heads = np.asarray(self.state.interests, dtype=np.float32)
            emb = self.assets.item_embeddings()
            if source == "model" or (source == "auto" and heads.ndim == 3 and heads.shape[1] >= 2):
                vectors = heads                    # same as backend.score_interests, via one BLAS call
            else:
                vectors = cluster_interests(self.positions, self.assets.items.codes[:, 0], emb, k,
                                            np.asarray(self.state.short, dtype=np.float32))
            b, kk, d = vectors.shape
            scores = (vectors.reshape(b * kk, d) @ emb.T).reshape(b, kk, -1).astype(np.float32, copy=False)
            eligible = getattr(self.assets.backend, "eligible", None)
            if eligible is not None:
                scores[..., ~eligible] = -np.inf
            for row, history in enumerate(self.positions):
                scores[row, :, history] = -np.inf
            self._cache[key] = scores
        return self._cache[key]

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


def cluster_interests(histories, clusters: np.ndarray, emb: np.ndarray, k: int, short: np.ndarray) -> np.ndarray:
    """K interest vectors per request from its history's first-level clusters (largest first, ties: most
    recent); slots without a cluster repeat the short vector."""
    out = np.repeat(short[:, None, :], k, axis=1).copy()
    for row, history in enumerate(histories):
        if not len(history):
            continue
        codes = clusters[history]
        counts: dict[int, int] = {}
        last: dict[int, int] = {}
        for i, c in enumerate(codes.tolist()):
            counts[c] = counts.get(c, 0) + 1
            last[c] = i
        ranked = sorted(counts, key=lambda c: (-counts[c], -last[c]))[:k]
        for slot, cluster in enumerate(ranked):
            vec = emb[history[codes == cluster]].mean(axis=0)
            norm = np.linalg.norm(vec)
            if norm > 0:
                out[row, slot] = vec / norm * max(np.linalg.norm(short[row]), 1e-6)
    return out
