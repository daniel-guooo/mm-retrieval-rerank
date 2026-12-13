"""Non-neural baselines: popularity and item-based kNN, both fitted on training users only."""
from __future__ import annotations

import numpy as np
import scipy.sparse as sp
import torch

from mmrr.v3.baselines.data import item_counts


class Popularity:
    """Score = number of occurrences of the item in training sequences (same list for every user)."""

    def __init__(self, sequences: list[np.ndarray], n_items: int):
        self.counts = item_counts(sequences, n_items).astype(np.float32)

    def score(self, histories: list[np.ndarray]) -> torch.Tensor:
        return torch.as_tensor(self.counts).expand(len(histories), -1)


class ItemKNN:
    """Item-based collaborative filtering on training sequences.

    Similarity between items i and j (rows of the user-item matrix of training users):

        sim(i, j) = c(i, j) / (n_i^alpha * n_j^(1 - alpha) + shrink)

    where c(i, j) counts co-occurrences. With ``window > 0`` only pairs at most ``window``
    positions apart in a user's sequence count, weighted by ``1 / distance`` (session-kNN style);
    ``window = 0`` is the classic whole-history co-occurrence. ``forward`` > 0 up-weights pairs where
    j follows i. Each row keeps its ``neighbors`` largest similarities (0 = keep all).
    A user scores ``sum_h decay^(age of h) * sim(h, .)`` over the history (age 0 = last item).
    """

    def __init__(self, sequences: list[np.ndarray], n_items: int, *, alpha=0.5, shrink=10.0, neighbors=0,
                 window=0, forward=0.0, decay=1.0, pop_weight=0.0):
        self.n_items, self.decay = n_items, decay
        size = n_items + 1
        rows, cols, vals = [], [], []
        for seq in sequences:
            seq = np.asarray(seq)
            n = len(seq)
            i, j = np.triu_indices(n, k=1)
            distance = j - i
            if window > 0:
                keep = distance <= window
                i, j, distance = i[keep], j[keep], distance[keep]
                weight = 1.0 / distance
            else:
                weight = np.ones(len(i))
            # j follows i: i -> j gets (1 + forward), j -> i gets 1.
            rows += [seq[i], seq[j]]
            cols += [seq[j], seq[i]]
            vals += [weight * (1.0 + forward), weight]
        co = sp.coo_matrix((np.concatenate(vals), (np.concatenate(rows), np.concatenate(cols))),
                           shape=(size, size)).tocsr()
        counts = item_counts(sequences, n_items).astype(np.float64)
        co.sum_duplicates()
        coo = co.tocoo()
        denom = np.power(np.maximum(counts[coo.row], 1), alpha) * np.power(np.maximum(counts[coo.col], 1), 1 - alpha)
        sim = sp.csr_matrix((coo.data / (denom + shrink), (coo.row, coo.col)), shape=(size, size))
        if neighbors > 0:
            sim = _top_k_rows(sim, neighbors)
        self.sim = sim.astype(np.float32).tocsr()
        pop = counts / max(counts.max(), 1.0)
        self.pop = (pop_weight * pop).astype(np.float32)

    def score(self, histories: list[np.ndarray]) -> torch.Tensor:
        weights = sp.lil_matrix((len(histories), self.n_items + 1), dtype=np.float32)
        for b, history in enumerate(histories):
            ages = np.arange(len(history))[::-1]
            for item, age in zip(history, ages):
                weights[b, item] += self.decay ** age
        scores = (weights.tocsr() @ self.sim).toarray() + self.pop[None, :]
        return torch.as_tensor(scores)


def _top_k_rows(matrix: sp.csr_matrix, k: int) -> sp.csr_matrix:
    matrix = matrix.tocsr()
    rows, cols, vals = [], [], []
    for r in range(matrix.shape[0]):
        start, end = matrix.indptr[r], matrix.indptr[r + 1]
        if end == start:
            continue
        data, index = matrix.data[start:end], matrix.indices[start:end]
        if len(data) > k:
            keep = np.argpartition(-data, k)[:k]
            data, index = data[keep], index[keep]
        rows.append(np.full(len(data), r))
        cols.append(index)
        vals.append(data)
    return sp.csr_matrix((np.concatenate(vals), (np.concatenate(rows), np.concatenate(cols))), shape=matrix.shape)
