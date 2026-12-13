"""A batch of retrieval requests: the user state (encoded once) plus scores shared by several routes."""
from __future__ import annotations

from typing import Sequence

import numpy as np

from mmrr.v3.retrieval.assets import FoldAssets


class RetrievalBatch:
    """``interests``: the (source, k) the multi route will ask for, scored in the same matrix product as the
    short vector (one pass over the item table instead of two)."""

    def __init__(self, assets: FoldAssets, histories: Sequence[Sequence[int]], state=None,
                 interests: tuple[str, int] | None = None):
        self.assets = assets
        self.histories = [[int(i) for i in h] for h in histories]
        self.positions = [assets.positions(h) for h in self.histories]
        self.positions = [p[p >= 0] for p in self.positions]
        self.state = state if state is not None else assets.backend.encode(self.histories)
        self.interests = interests
        self._cache: dict = {}

    def __len__(self) -> int:
        return len(self.histories)

    @property
    def item_ids(self) -> np.ndarray:
        return self.assets.items.item_ids

    def _score(self, vectors: np.ndarray) -> np.ndarray:
        """(B, R, d) query vectors -> (B, R, N) dot products with the user model's output item vectors;
        ineligible and watched items -inf. Same values as the backend's score_all / score_interests."""
        import torch

        b, r, d = vectors.shape
        flat = torch.from_numpy(np.ascontiguousarray(vectors.reshape(b * r, d), dtype=np.float32))
        scores = torch.mm(flat, self.assets.item_embeddings_t(torch=True)).numpy().reshape(b, r, -1)
        eligible = getattr(self.assets.backend, "eligible", None)
        if eligible is not None:
            scores[..., ~eligible] = -np.inf
        for row, history in enumerate(self.positions):
            scores[row, :, history] = -np.inf
        return scores

    def _interest_vectors(self, source: str, k: int) -> np.ndarray:
        heads = np.asarray(self.state.interests, dtype=np.float32)
        if source == "model" or (source == "auto" and heads.ndim == 3 and heads.shape[1] >= 2):
            return heads
        return cluster_interests(self.positions, self.assets.items.codes[:, 0], self.assets.item_embeddings(), k,
                                 np.asarray(self.state.short, dtype=np.float32))

    def user_scores(self) -> np.ndarray:
        """(B, N) short-vector scores, watched items -inf (seq, cluster and explore share it)."""
        if "user" not in self._cache:
            short = np.asarray(self.state.short, dtype=np.float32)[:, None, :]
            key = None if self.interests is None else ("interests", *self.interests)
            if key is not None and key not in self._cache:
                vectors = self._interest_vectors(*self.interests)
                scores = self._score(np.concatenate([short, vectors], axis=1))
                self._cache["user"], self._cache[key] = scores[:, 0], scores[:, 1:]
            else:
                self._cache["user"] = self._score(short)[:, 0]
        return self._cache["user"]

    def interest_scores(self, source: str = "auto", k: int = 4) -> np.ndarray:
        """(B, K, N) interest scores, watched items -inf.

        ``model``: the user model's interest head. ``clusters``: K vectors built from the history (mean output
        embedding of the history items in each of the K largest first-level semantic-ID clusters). ``auto``:
        the head when it has at least two interests, else clusters.
        """
        key = ("interests", source, k)
        if key not in self._cache:
            if self.interests == (source, k) and "user" not in self._cache:
                self.user_scores()
            else:
                self._cache[key] = self._score(self._interest_vectors(source, k))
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
