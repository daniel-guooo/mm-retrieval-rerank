"""Training sequences, item catalog and item-side inputs for the WS4 user model.

Row convention (design doc 4.1): row 0 = PAD, row 1 = UNKNOWN, item ``item_ids[i]`` is row ``i + 2``.
Every training input comes from training users only; a fold model drops the users of its fold,
including from item frequencies and the ID vocabulary.
"""
from __future__ import annotations

from dataclasses import dataclass, field
from pathlib import Path
from typing import Iterator, Mapping

import numpy as np

from mmrr.artifacts import sha256
from mmrr.v3 import contracts, paths

PAD, UNKNOWN, FIRST_ITEM = 0, 1, 2


@dataclass
class Catalog:
    item_ids: np.ndarray  # (N,) int64, strictly increasing

    def __post_init__(self):
        self.item_ids = np.asarray(self.item_ids, dtype=np.int64)
        contracts.validate_item_ids(self.item_ids)
        if np.any(np.diff(self.item_ids) <= 0):
            raise ValueError("catalog item_ids must be sorted")

    @property
    def n_items(self) -> int:
        return len(self.item_ids)

    @property
    def n_rows(self) -> int:
        return len(self.item_ids) + FIRST_ITEM

    def rows(self, items) -> np.ndarray:
        items = np.asarray(items, dtype=np.int64)
        index = np.searchsorted(self.item_ids, items)
        index = np.clip(index, 0, len(self.item_ids) - 1)
        found = self.item_ids[index] == items
        return np.where(found, index + FIRST_ITEM, UNKNOWN).astype(np.int64)


@dataclass
class ItemInputs:
    """Per-row item features (row 0 PAD and row 1 UNKNOWN are zero)."""
    catalog: Catalog
    content: np.ndarray | None          # (n_rows, c) float32
    codes: np.ndarray | None            # (n_rows, levels) int64, 0 = none, code + 1 otherwise
    codebook_size: int
    hashes: dict = field(default_factory=dict)


def _resolve(source: str, fold: int | None) -> Path:
    """Published WS3 artifacts keep the full version at the root and fold versions in fold{k}/;
    a fold model must get its fold version (behaviour-derived features would leak otherwise)."""
    kind, _, name = source.partition(":")
    if kind == "ws3":
        directory = paths.artifact_dir("WS3", name)
        contracts.verify_published(directory)
        if fold is not None:
            if not (directory / f"fold{fold}").is_dir():
                raise FileNotFoundError(f"{directory}: no fold{fold}/ version for a fold model")
            directory = directory / f"fold{fold}"
    elif kind == "dir":
        directory = Path(name).expanduser()
        if fold is not None and (directory / f"fold{fold}").is_dir():
            directory = directory / f"fold{fold}"
    else:
        raise ValueError(f"unknown source {source!r}; use clip, ws3:<name> or dir:<path>")
    return directory


def _check_fold(directory: Path, meta: Mapping, fold: int | None) -> None:
    if "fold" in meta and meta["fold"] != fold and (fold is not None or directory.name.startswith("fold")):
        raise ValueError(f"{directory}: artifact fold {meta['fold']!r} != requested {fold!r}")


def _align(item_ids: np.ndarray, source_ids: np.ndarray, values: np.ndarray, what: str) -> np.ndarray:
    order = np.argsort(source_ids)
    position = np.searchsorted(source_ids[order], item_ids)
    position = np.clip(position, 0, len(source_ids) - 1)
    if np.any(source_ids[order][position] != item_ids):
        raise ValueError(f"{what} does not cover the catalog")
    return values[order][position]


def load_catalog(clip_dir: Path | None = None) -> tuple[Catalog, dict]:
    clip_dir = clip_dir or paths.clip_cache_dir()
    ids = np.load(clip_dir / "item_ids.npy")
    return Catalog(ids), {"clip/item_ids.npy": sha256(clip_dir / "item_ids.npy")}


def load_item_inputs(cfg: Mapping, catalog: Catalog, fold: int | None,
                     clip_dir: Path | None = None) -> ItemInputs:
    hashes: dict[str, str] = {}
    content = codes = None
    codebook = 0
    pad = np.zeros
    if "content" in cfg["item_encoding"]:
        source = cfg["content_vectors"]
        if source == "clip":
            clip_dir = clip_dir or paths.clip_cache_dir()
            ids = np.load(clip_dir / "item_ids.npy")
            text = np.load(clip_dir / "item_text.npy").astype(np.float32)
            image = np.load(clip_dir / "item_img.npy").astype(np.float32)
            has_image = np.load(clip_dir / "item_has_img.npy").astype(bool)
            image = image * has_image[:, None]
            values = np.concatenate([text, image], axis=1)
            for name in ("item_ids.npy", "item_text.npy", "item_img.npy", "item_has_img.npy"):
                hashes[f"clip/{name}"] = sha256(clip_dir / name)
        else:
            directory = _resolve(source, fold)
            ids, values, meta = contracts.read_vectors(directory)
            _check_fold(directory, meta, fold)
            values = values.astype(np.float32)
            hashes[f"{source}/vectors.npy"] = sha256(directory / "vectors.npy")
            hashes[f"{source}/item_ids.npy"] = sha256(directory / "item_ids.npy")
        aligned = _align(catalog.item_ids, np.asarray(ids, dtype=np.int64), values, source)
        content = np.concatenate([pad((FIRST_ITEM, aligned.shape[1]), np.float32), aligned]).astype(np.float32)
    if "semantic_id" in cfg["item_encoding"]:
        source = cfg["semantic_ids"]
        directory = _resolve(source, fold)
        ids, raw, meta = contracts.read_semantic_ids(directory)
        _check_fold(directory, meta, fold)
        codebook = int(meta.get("codebook_size", int(raw.max()) + 1))
        aligned = _align(catalog.item_ids, np.asarray(ids, dtype=np.int64), raw.astype(np.int64), source) + 1
        codes = np.concatenate([np.zeros((FIRST_ITEM, aligned.shape[1]), np.int64), aligned])
        hashes[f"{source}/codes.npy"] = sha256(directory / "codes.npy")
    return ItemInputs(catalog, content, codes, codebook, hashes)


# ---------------------------------------------------------------- sequences

@dataclass
class TrainData:
    users: list[str]
    sequences: list[np.ndarray]   # rows, oldest -> newest (full user sequence)
    folds: np.ndarray             # (U,) fold of each user
    n_targets: int

    def frequencies(self, n_rows: int) -> np.ndarray:
        freq = np.zeros(n_rows, dtype=np.int64)
        for seq in self.sequences:
            np.add.at(freq, seq, 1)
        freq[:FIRST_ITEM] = 0
        return freq


def sequences_from_queries(frame, catalog: Catalog, exclude_fold: int | None = None) -> TrainData:
    """Rebuild each training user's full sequence from the protocol A train query table."""
    frame = frame.sort_values(["user", "prefix_end"], kind="stable")
    users, sequences, folds = [], [], []
    for user, group in frame.groupby("user", sort=True):
        fold = int(group["fold"].iloc[0])
        if exclude_fold is not None and fold == exclude_fold:
            continue
        ends = group["prefix_end"].to_numpy()
        if ends[0] != 1 or np.any(np.diff(ends) != 1):
            raise ValueError(f"user {user}: train queries are not contiguous")
        items = [int(group["history"].iloc[0][0])] + [int(t) for t in group["target"]]
        users.append(str(user))
        sequences.append(catalog.rows(items))
        folds.append(fold)
    n_targets = int(sum(len(s) - 1 for s in sequences))
    return TrainData(users, sequences, np.asarray(folds, dtype=np.int64), n_targets)


@dataclass
class Batch:
    tokens: np.ndarray    # (B, T) rows, right-padded with PAD
    targets: np.ndarray   # (B, T) rows, 0 where no loss
    users: np.ndarray     # (B,) index into TrainData.sequences


def _pad(rows: list[np.ndarray], width: int) -> np.ndarray:
    out = np.zeros((len(rows), width), dtype=np.int64)
    for i, r in enumerate(rows):
        out[i, :len(r)] = r
    return out


def window_batches(data: TrainData, history_len: int, batch_targets: int, rng: np.random.Generator,
                   long_sequences: str = "random", bucket: bool = True) -> Iterator[Batch]:
    """Causal windows of up to ``history_len + 1`` items; every position is a target.

    Users are shuffled, bucketed by length inside chunks to limit padding (``bucket=False`` keeps the
    shuffled order, so long and short users share batches), cut into batches of about
    ``batch_targets`` targets, and the batch order is shuffled again.
    """
    span = history_len + 1
    windows = []
    for index, seq in enumerate(data.sequences):
        if len(seq) > span:
            start = int(rng.integers(0, len(seq) - span + 1)) if long_sequences == "random" else len(seq) - span
            seq = seq[start:start + span]
        windows.append((index, seq))
    order = rng.permutation(len(windows))
    chunk = max(1, batch_targets // 4) * 50
    batches = []
    for lo in range(0, len(order), chunk):
        part = order[lo:lo + chunk].tolist()
        if bucket:
            part = sorted(part, key=lambda i: (len(windows[i][1]), i))
        current, count = [], 0
        for i in part:
            current.append(i)
            count += len(windows[i][1]) - 1
            if count >= batch_targets:
                batches.append(current)
                current, count = [], 0
        if current:
            batches.append(current)
    for b in rng.permutation(len(batches)).tolist():
        members = batches[b]
        seqs = [windows[i][1] for i in members]
        width = max(len(s) for s in seqs) - 1
        tokens = _pad([s[:-1] for s in seqs], width)
        targets = _pad([s[1:] for s in seqs], width)
        yield Batch(tokens, targets, np.asarray([windows[i][0] for i in members], dtype=np.int64))


def prefix_batches(data: TrainData, history_len: int, batch_targets: int,
                   rng: np.random.Generator) -> Iterator[Batch]:
    """One sequence per training query (history capped at ``history_len``), loss at its last position."""
    queries = [(u, end) for u, seq in enumerate(data.sequences) for end in range(1, len(seq))]
    order = rng.permutation(len(queries))
    for lo in range(0, len(order), batch_targets):
        members = [queries[i] for i in order[lo:lo + batch_targets].tolist()]
        histories = [data.sequences[u][max(0, end - history_len):end] for u, end in members]
        width = max(len(h) for h in histories)
        tokens = _pad(histories, width)
        targets = np.zeros_like(tokens)
        for row, (h, (u, end)) in enumerate(zip(histories, members)):
            targets[row, len(h) - 1] = data.sequences[u][end]
        yield Batch(tokens, targets, np.asarray([u for u, _ in members], dtype=np.int64))


def history_tokens(histories, catalog: Catalog, history_len: int) -> tuple[np.ndarray, np.ndarray]:
    """Raw-ID histories -> right-padded rows (B, T) and lengths; an empty history becomes [UNKNOWN]."""
    rows = []
    for history in histories:
        tail = list(history)[-history_len:]
        rows.append(catalog.rows(tail) if tail else np.asarray([UNKNOWN], dtype=np.int64))
    lengths = np.asarray([len(r) for r in rows], dtype=np.int64)
    return _pad(rows, int(lengths.max()) if len(rows) else 1), lengths
