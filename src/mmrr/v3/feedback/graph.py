"""Behaviour graph and popularity that are updated day by day (design doc 10.1).

Both keep exponentially time-decayed weights: an event at time t counts 0.5 ** ((now - t) / half_life)
at time ``now``. ``half_life_days <= 0`` switches decay off (every event counts 1 forever), which is the
"no time decay" ablation of the behaviour graph. Updating with a later batch first decays everything to
the batch's reference time, so building once over all events and updating day by day give the same
weights (tested).

The graph is directed: in a user's time-ordered sequence, every item points to each of the next
``window`` items with weight 1 / distance (item-to-item transitions, the V2 behaviour route).
Scores for a user: the last ``recent`` history items, weighted 1 / (1 + k) from the newest (k = 0),
times the graph normalised as w(a, b) / sqrt(out(a) * in(b)).
"""
from __future__ import annotations

from dataclasses import dataclass, field

import numpy as np
from scipy import sparse

DAY_MS = 86_400_000


def decay_factor(age_ms, half_life_days: float) -> np.ndarray:
    age = np.maximum(np.asarray(age_ms, dtype=np.float64), 0.0)
    if half_life_days <= 0:
        return np.ones_like(age)
    return np.power(0.5, age / (half_life_days * DAY_MS))


@dataclass
class DecayedPopularity:
    """Time-decayed interaction counts per catalog index (0..N-1)."""
    n_items: int
    half_life_days: float
    counts: np.ndarray = field(default=None)
    now_ms: int = 0

    def __post_init__(self):
        if self.counts is None:
            self.counts = np.zeros(self.n_items, dtype=np.float64)

    def update(self, index: np.ndarray, times_ms: np.ndarray, now_ms: int) -> None:
        """Add events (catalog index, time) and move the reference time to ``now_ms`` (>= every time)."""
        index = np.asarray(index, dtype=np.int64)
        times = np.asarray(times_ms, dtype=np.int64)
        if len(times) and times.max() > now_ms:
            raise ValueError("popularity update: event after the reference time")
        if now_ms < self.now_ms:
            raise ValueError("popularity update: time goes backwards")
        self.counts *= decay_factor(now_ms - self.now_ms, self.half_life_days)
        keep = index >= 0
        np.add.at(self.counts, index[keep], decay_factor(now_ms - times[keep], self.half_life_days))
        self.now_ms = int(now_ms)

    def scores(self) -> np.ndarray:
        return np.log1p(self.counts)


class BehaviorGraph:
    """Directed item-to-item transition graph with optional time decay."""

    def __init__(self, n_items: int, window: int, half_life_days: float, recent: int):
        if window < 1 or recent < 1:
            raise ValueError("window and recent must be >= 1")
        self.n, self.window, self.half_life, self.recent = n_items, window, half_life_days, recent
        self.weights = sparse.csr_matrix((n_items, n_items), dtype=np.float64)
        self.now_ms = 0
        self._normalised = None

    @staticmethod
    def pairs(sequences, times, new_from, window: int):
        """Transitions (source, target, distance, target time) whose target position is >= ``new_from``.

        sequences / times: per user, catalog indices (-1 = unknown, skipped) and times, oldest first;
        new_from: per user, first position that is new in this batch (earlier ones are context only)."""
        src, dst, dist, when = [], [], [], []
        for seq, ts, start in zip(sequences, times, new_from):
            seq = np.asarray(seq, dtype=np.int64)
            ts = np.asarray(ts, dtype=np.int64)
            for k in range(1, window + 1):
                lo = max(int(start), k)
                if lo >= len(seq):
                    continue
                s, d = seq[lo - k:len(seq) - k], seq[lo:]
                ok = (s >= 0) & (d >= 0) & (s != d)
                src.append(s[ok])
                dst.append(d[ok])
                dist.append(np.full(int(ok.sum()), k, dtype=np.int64))
                when.append(ts[lo:][ok])
        if not src:
            empty = np.zeros(0, dtype=np.int64)
            return empty, empty, empty, empty
        return np.concatenate(src), np.concatenate(dst), np.concatenate(dist), np.concatenate(when)

    def update(self, sequences, times, new_from, now_ms: int) -> int:
        """Decay to ``now_ms`` and add the new transitions; returns how many were added."""
        if now_ms < self.now_ms:
            raise ValueError("graph update: time goes backwards")
        src, dst, dist, when = self.pairs(sequences, times, new_from, self.window)
        if len(when) and when.max() > now_ms:
            raise ValueError("graph update: transition after the reference time")
        factor = float(decay_factor(now_ms - self.now_ms, self.half_life))
        values = decay_factor(now_ms - when, self.half_life) / dist
        added = sparse.csr_matrix((values, (src, dst)), shape=(self.n, self.n))
        self.weights = (self.weights * factor + added).tocsr()
        self.weights.sum_duplicates()
        self.now_ms = int(now_ms)
        self._normalised = None
        return int(len(values))

    def normalised(self) -> sparse.csr_matrix:
        if self._normalised is None:
            out = np.asarray(self.weights.sum(axis=1)).ravel()
            inn = np.asarray(self.weights.sum(axis=0)).ravel()
            ro = np.where(out > 0, 1.0 / np.sqrt(np.maximum(out, 1e-300)), 0.0)
            ri = np.where(inn > 0, 1.0 / np.sqrt(np.maximum(inn, 1e-300)), 0.0)
            self._normalised = (sparse.diags(ro) @ self.weights @ sparse.diags(ri)).tocsr()
        return self._normalised

    def scores(self, histories) -> np.ndarray:
        """histories: per query, catalog indices oldest first (-1 skipped) -> dense (B, N) float32."""
        rows, cols, vals = [], [], []
        for r, history in enumerate(histories):
            tail = [int(i) for i in history if i >= 0][-self.recent:][::-1]
            for k, item in enumerate(tail):
                rows.append(r)
                cols.append(item)
                vals.append(1.0 / (1 + k))
        h = sparse.csr_matrix((vals, (rows, cols)), shape=(len(histories), self.n))
        return np.asarray((h @ self.normalised()).todense(), dtype=np.float32)
