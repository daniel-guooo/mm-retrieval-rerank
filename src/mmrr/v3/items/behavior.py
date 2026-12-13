"""Training-user behaviour for the item module: folds, frequencies and positive pairs.

Leakage rule (design doc 3.4): only training users are read. ``users_for(fold)`` returns every
training user for the full version (fold=None) and the users *outside* fold k for fold k, so a
fold-k artifact never sees the behaviour of the fold-k users it will later score.
"""
from __future__ import annotations

from pathlib import Path
from typing import Mapping, Sequence

import numpy as np

from mmrr.v3.data import queries

PAIR_KINDS = ("transition", "co_occurrence")


class TrainingBehavior:
    def __init__(self, sequences: Sequence[tuple[str, list[int]]], folds: int, seed: int):
        self.sequences = list(sequences)
        self.assignment = queries.fold_assignment([u for u, _ in self.sequences], folds, seed)
        self.folds = folds
        self.seed = seed

    @classmethod
    def load(cls, data_root: Path, dataset: str, folds: int, seed: int) -> "TrainingBehavior":
        return cls(queries.read_split(Path(data_root), dataset, "train"), folds, seed)

    def users_for(self, fold: int | None) -> list[tuple[str, list[int]]]:
        if fold is None:
            return self.sequences
        if not 0 <= fold < self.folds:
            raise ValueError(f"fold must be in 0..{self.folds - 1}")
        return [(u, items) for u, items in self.sequences if self.assignment[u] != fold]

    def excluded_users(self, fold: int | None) -> set[str]:
        return set() if fold is None else {u for u, _ in self.sequences if self.assignment[u] == fold}


def item_index(item_ids: np.ndarray) -> dict[int, int]:
    return {int(item): row for row, item in enumerate(item_ids.tolist())}


def frequency(sequences: Sequence[tuple[str, list[int]]], index: Mapping[int, int]) -> np.ndarray:
    """Occurrences of each catalog item in the given sequences (unknown ids are an error)."""
    counts = np.zeros(len(index), dtype=np.int64)
    for _, items in sequences:
        for item in items:
            counts[index[item]] += 1
    return counts


def positive_pairs(sequences: Sequence[tuple[str, list[int]]], index: Mapping[int, int], window: int,
                   kinds: Sequence[str], max_co_occurrence_span: int = 50):
    """Item-row pairs (a, b, kind) from the given users' sequences.

    transition: b follows a within ``window`` steps; co_occurrence: same user, farther apart
    (at most ``max_co_occurrence_span`` steps, which bounds very long sequences). Self pairs
    (repeat views) are dropped. Returns int32 arrays a, b and int8 kind codes (PAIR_KINDS order).
    """
    unknown = set(kinds) - set(PAIR_KINDS)
    if unknown:
        raise ValueError(f"unknown pair kinds {sorted(unknown)}")
    use_transition, use_co = "transition" in kinds, "co_occurrence" in kinds
    a_parts, b_parts, k_parts = [], [], []
    for _, items in sequences:
        rows = np.fromiter((index[i] for i in items), dtype=np.int64, count=len(items))
        n = len(rows)
        if n < 2:
            continue
        span = max_co_occurrence_span if use_co else window
        for distance in range(1, min(n - 1, span) + 1):
            if distance <= window and not use_transition:
                continue
            if distance > window and not use_co:
                break
            a, b = rows[:-distance], rows[distance:]
            keep = a != b
            a_parts.append(a[keep])
            b_parts.append(b[keep])
            k_parts.append(np.full(int(keep.sum()), 0 if distance <= window else 1, dtype=np.int8))
    if not a_parts:
        empty = np.zeros(0, dtype=np.int32)
        return empty, empty, np.zeros(0, dtype=np.int8)
    return (np.concatenate(a_parts).astype(np.int32), np.concatenate(b_parts).astype(np.int32),
            np.concatenate(k_parts))


def pair_weights(a: np.ndarray, b: np.ndarray, kind: np.ndarray, freq: np.ndarray,
                 kind_weights: Mapping[str, float], popularity: str) -> np.ndarray:
    """Sampling weight per pair: kind weight x popularity damping (design 5.2: 1 / log(1 + freq))."""
    weights = np.asarray([kind_weights.get(name, 1.0) for name in PAIR_KINDS], dtype=np.float64)[kind]
    if popularity == "inv_log_freq":
        fa = np.log1p(freq[a].astype(np.float64))
        fb = np.log1p(freq[b].astype(np.float64))
        weights = weights / np.sqrt(np.maximum(fa, 1e-12) * np.maximum(fb, 1e-12))
    elif popularity != "none":
        raise ValueError(f"unknown popularity damping {popularity!r}")
    return weights
