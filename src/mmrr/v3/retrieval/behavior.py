"""Sparse co-visitation and ordered-transition graph (V2 ``BehaviorIndex`` semantics, vectorised).

V2 (``mmrr.behavior``): ``freq[i]`` = users whose distinct history contains ``i``; ``covisit[s, c]`` =
users holding both; ``transition[s, c]`` = sum of ``1 / distance`` for ``c`` within the next three
positions after ``s``. A request scores ``c`` as
``sum_age decay**age * edge[s, c] / sqrt(freq[s] * freq[c])`` over its most recent history items.
Here both graphs are CSR matrices over catalog positions, so a batch is one sparse product.
The graph for fold ``k`` is built without the fold-``k`` training users (cross-fitting).
"""
from __future__ import annotations

from typing import Iterable, Sequence

import numpy as np
from scipy import sparse

from mmrr.v3.retrieval.base import RouteOutput, top_items

TRANSITION_WINDOW = 3


class BehaviorGraph:
    def __init__(self, sequences: Iterable[Sequence[int]], positions, n_items: int,
                 window: int = TRANSITION_WINDOW):
        """``sequences`` are raw item ids; ``positions`` maps an id array to catalog positions (-1 unknown)."""
        user_rows, user_cols = [], []
        src, dst, weight = [], [], []
        n_users = 0
        for items in sequences:
            pos = positions(np.asarray(items, dtype=np.int64))
            if (pos < 0).any():
                raise ValueError("a behaviour sequence holds an item outside the catalog")
            distinct = np.unique(pos)
            user_rows.append(np.full(len(distinct), n_users, dtype=np.int64))
            user_cols.append(distinct)
            n_users += 1
            for distance in range(1, window + 1):
                if len(pos) <= distance:
                    break
                a, b = pos[:-distance], pos[distance:]
                keep = a != b
                src.append(a[keep])
                dst.append(b[keep])
                weight.append(np.full(int(keep.sum()), 1.0 / distance))
        self.n_items = n_items
        self.n_users = n_users
        if n_users:
            rows, cols = np.concatenate(user_rows), np.concatenate(user_cols)
        else:
            rows = cols = np.zeros(0, dtype=np.int64)
        incidence = sparse.csr_matrix((np.ones(len(rows), dtype=np.float64), (rows, cols)),
                                      shape=(n_users, n_items))
        self.freq = np.asarray(incidence.sum(axis=0)).ravel()
        covisit = (incidence.T @ incidence).tocsr()
        covisit.setdiag(0)
        covisit.eliminate_zeros()
        if src:
            s, d, w = np.concatenate(src), np.concatenate(dst), np.concatenate(weight)
        else:
            s = d = np.zeros(0, dtype=np.int64)
            w = np.zeros(0)
        transition = sparse.csr_matrix((w, (s, d)), shape=(n_items, n_items))
        transition.sum_duplicates()
        inv = np.zeros(n_items)
        nz = self.freq > 0
        inv[nz] = 1.0 / np.sqrt(self.freq[nz])
        scale = sparse.diags(inv)
        self.edges = {"covisit": (scale @ covisit @ scale).tocsr().astype(np.float32),
                      "transition": (scale @ transition @ scale).tocsr().astype(np.float32)}

    def query_matrix(self, histories: Sequence[np.ndarray], recent: int, decay: float) -> sparse.csr_matrix:
        rows, cols, vals = [], [], []
        for row, history in enumerate(histories):
            tail = np.asarray(history[-recent:], dtype=np.int64) if recent else np.asarray(history, dtype=np.int64)
            ages = np.arange(len(tail) - 1, -1, -1)
            keep = tail >= 0
            rows.append(np.full(int(keep.sum()), row))
            cols.append(tail[keep])
            vals.append(decay ** ages[keep])
        if not rows:
            return sparse.csr_matrix((0, self.n_items), dtype=np.float32)
        return sparse.csr_matrix((np.concatenate(vals).astype(np.float32),
                                  (np.concatenate(rows), np.concatenate(cols))),
                                 shape=(len(histories), self.n_items))

    def scores(self, histories: Sequence[np.ndarray], edge: str, recent: int, decay: float) -> np.ndarray:
        """(B, N) dense scores; history positions are -inf."""
        query = self.query_matrix(histories, recent, decay)
        out = np.asarray((query @ self.edges[edge]).todense(), dtype=np.float32)
        for row, history in enumerate(histories):
            h = np.asarray(history, dtype=np.int64)
            out[row, h[h >= 0]] = -np.inf
        return out

    def retrieve(self, histories: Sequence[np.ndarray], edge: str, k: int, recent: int, decay: float,
                 labels: np.ndarray | None = None) -> RouteOutput:
        """Top-k positive-score items per request (ties by catalog position), history excluded."""
        result = (self.query_matrix(histories, recent, decay) @ self.edges[edge]).tocsr()
        out = []
        for row, history in enumerate(histories):
            lo, hi = result.indptr[row], result.indptr[row + 1]
            cols, vals = result.indices[lo:hi], result.data[lo:hi]
            keep = (vals > 0) & ~np.isin(cols, history)
            cols, vals = cols[keep], vals[keep]
            if k < len(cols):
                threshold = np.partition(vals, len(vals) - k)[len(vals) - k]
                above = vals > threshold
                ties = np.flatnonzero(vals == threshold)
                ties = ties[np.argsort(cols[ties], kind="stable")][:k - int(above.sum())]
                sel = np.concatenate([np.flatnonzero(above), ties])
                cols, vals = cols[sel], vals[sel]
            order = np.lexsort((cols, -vals))
            ids = cols[order] if labels is None else labels[cols[order]]
            out.append([(int(i), float(v)) for i, v in zip(ids, vals[order])])
        return out
