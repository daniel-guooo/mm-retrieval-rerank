"""Inputs shared by every WS2 baseline: catalog rows, training sequences and holdout queries.

Item rows are 1-based (row 0 is padding); ``catalog.item_ids[row - 1]`` is the raw item id.
Everything is read from the ``v3-prepare-queries`` parquet tables and the catalog id list.
"""
from __future__ import annotations

from dataclasses import dataclass
from pathlib import Path

import numpy as np

from mmrr.artifacts import sha256
from mmrr.v3 import contracts, paths

TIERS = {50: "val", 5: "val_h5"}


@dataclass(frozen=True)
class Catalog:
    item_ids: np.ndarray  # (N,) int64, ascending

    @property
    def size(self) -> int:
        return int(len(self.item_ids))

    def rows(self, items) -> np.ndarray:
        """Raw item ids -> 1-based rows; unknown ids map to 0."""
        items = np.asarray(items, dtype=np.int64)
        index = np.searchsorted(self.item_ids, items)
        index = np.clip(index, 0, self.size - 1)
        found = self.item_ids[index] == items
        return np.where(found, index + 1, 0).astype(np.int64)


def load_catalog(path: Path | None = None) -> tuple[Catalog, str]:
    path = path or paths.clip_cache_dir() / "item_ids.npy"
    ids = np.load(path, allow_pickle=False).astype(np.int64)
    contracts.validate_item_ids(ids)
    if np.any(np.diff(ids) <= 0):
        raise ValueError("catalog item ids must be ascending")
    return Catalog(ids), sha256(path)


@dataclass
class Holdout:
    query_ids: list[str]
    histories: list[np.ndarray]  # 1-based rows, oldest first, at most history_len
    targets: np.ndarray  # 1-based rows (0 if the target is outside the catalog)
    target_ids: np.ndarray  # raw ids

    def __len__(self) -> int:
        return len(self.query_ids)


def queries_path(name: str, directory: Path | None = None) -> Path:
    return (directory or paths.queries_dir()) / f"{name}.parquet"


def train_sequences(catalog: Catalog, directory: Path | None = None) -> list[np.ndarray]:
    """Rebuild each training user's full sequence (rows) from the per-position query table."""
    frame = contracts.read_queries(queries_path("train", directory))
    frame = frame.sort_values(["user", "prefix_end"], kind="stable")
    sequences = []
    for _, group in frame.groupby("user", sort=False):
        ends = group["prefix_end"].to_numpy()
        if ends[0] != 1 or np.any(np.diff(ends) != 1):
            raise ValueError(f"training user {group['user'].iloc[0]} has gaps in prefix_end")
        items = [group["history"].iloc[0][0], *group["target"].tolist()]
        rows = catalog.rows(items)
        if np.any(rows == 0):
            raise ValueError("training items outside the catalog")
        sequences.append(rows)
    return sequences


def holdout(catalog: Catalog, history_len: int, directory: Path | None = None, split: str = "val") -> Holdout:
    if split != "val":
        raise PermissionError("WS2 tunes and reports on validation only; test is reserved for WS9")
    name = TIERS[history_len]
    frame = contracts.read_queries(queries_path(name, directory), split, history_len)
    histories = [catalog.rows(h) for h in frame["history"]]
    histories = [h[h > 0] for h in histories]
    targets = frame["target"].to_numpy(dtype=np.int64)
    return Holdout(frame["query_id"].astype(str).tolist(), histories, catalog.rows(targets), targets)


def item_counts(sequences: list[np.ndarray], n_items: int) -> np.ndarray:
    """Occurrences of each row in the training sequences, shape (N + 1,), index 0 unused."""
    counts = np.zeros(n_items + 1, dtype=np.int64)
    for seq in sequences:
        np.add.at(counts, seq, 1)
    return counts


@dataclass
class Windows:
    """Training windows for sequence models.

    ``tokens[i]`` is a window of item rows; ``supervise_from[i]`` is the first target position
    (1-based inside the window) whose next-item loss counts. Every training target is supervised
    exactly once per epoch with up to ``history_len`` items of context, which matches the
    validation inputs (the last ``history_len`` items).
    """
    tokens: list[np.ndarray]
    supervise_from: np.ndarray

    def __len__(self) -> int:
        return len(self.tokens)


def windows(sequences: list[np.ndarray], history_len: int) -> Windows:
    tokens, starts = [], []
    span = history_len + 1
    for seq in sequences:
        n = len(seq)
        tokens.append(seq[:span])
        starts.append(1)
        # Targets beyond the first window: one window per target with full context, last position only.
        for end in range(span, n):
            tokens.append(seq[end - history_len:end + 1])
            starts.append(history_len)
    return Windows(tokens, np.asarray(starts, dtype=np.int64))
