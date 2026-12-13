"""ItemStore: the one way downstream modules read item features (design doc 4.3).

Row conventions
- ``item_ids``: catalog ids in ascending order; every ``(N, ...)`` array follows this order.
- ``index(item_id)``: 0-based position in ``item_ids`` (row of ``vectors(...)``).
- ``row(item_id)``: model row, ``index + 2``; row 0 = PAD, row 1 = UNKNOWN (unknown ids map to 1).
  ``vectors(name, fold, padded=True)`` returns an ``(N + 2, d)`` table in model-row order.

Two layouts are supported:
- ``ItemStore.local(root)``: ``$MMRR_OUTPUT_ROOT/v3/items/`` as written by v3-build-items etc.;
- ``ItemStore.published()``: the WS3 artifacts in ``$MMRR_SHARED_ROOT/artifacts/ws3/``
  (each artifact's MANIFEST.json is verified on first use).

Every load checks that the artifact's item_ids equal the store's and that its fold matches.
"""
from __future__ import annotations

from pathlib import Path

import numpy as np

from mmrr.v3 import contracts, paths

PAD, UNKNOWN, ROW_OFFSET = 0, 1, 2
FOLD_ROOTS = ("aligned_v1",)
CLIP_VECTORS = ("text_clip", "cover_clip", "fusion_clip")

# published artifact names (WS3) -> what they hold
PUBLISHED = {
    "item_table": "item_table",
    "hashtags": "hashtags",
    "vectors_clip": "vectors_clip",       # text_clip/, cover_clip/, fusion_clip/
    "vectors_aligned": "vectors_aligned",  # aligned_v1 full at root, fold{k}/
    "semantic_ids": "semantic_ids",        # aligned_v1 codes full at root, fold{k}/
    "semantic_ids_clip": "semantic_ids_clip",
}


class Layout:
    """Maps (kind, name, fold) to a directory."""

    def __init__(self, root: Path, published: bool):
        self.root = Path(root)
        self.published = published
        self._verified: set[Path] = set()

    def _artifact(self, name: str) -> Path:
        directory = self.root / PUBLISHED[name]
        if directory not in self._verified:
            contracts.verify_published(directory)
            self._verified.add(directory)
        return directory

    @staticmethod
    def _fold(base: Path, fold: int | None) -> Path:
        return base if fold is None else base / f"fold{fold}"

    def table(self) -> Path:
        return (self._artifact("item_table") if self.published else self.root) / "item_table.parquet"

    def hashtags(self) -> Path:
        return self._artifact("hashtags") if self.published else self.root / "hashtags"

    def vectors(self, name: str, fold: int | None) -> Path:
        if not self.published:
            return self._fold(self.root / "vectors" / name, fold)
        if name in CLIP_VECTORS:
            if fold is not None:
                raise ValueError(f"{name} uses no behaviour and has no fold versions")
            return self._artifact("vectors_clip") / name
        if name == "aligned_v1":
            return self._fold(self._artifact("vectors_aligned"), fold)
        raise KeyError(f"unknown published vectors {name!r}")

    def semantic_ids(self, name: str, fold: int | None) -> Path:
        if not self.published:
            return self._fold(self.root / "semantic_ids" / name, fold)
        if name == "aligned_v1":
            return self._fold(self._artifact("semantic_ids"), fold)
        if name == "clip_v1":
            if fold is not None:
                raise ValueError("clip_v1 codes use no behaviour and have no fold versions")
            return self._artifact("semantic_ids_clip")
        raise KeyError(f"unknown published semantic ids {name!r}")


class ItemStore:
    def __init__(self, layout: Layout):
        import pandas as pd

        self.layout = layout
        table = pd.read_parquet(layout.table())
        self.table = table
        self.item_ids = table["item_id"].to_numpy(dtype=np.int64)
        contracts.validate_item_ids(self.item_ids)
        if np.any(np.diff(self.item_ids) <= 0):
            raise contracts.ContractError("item_table must be sorted by item_id")
        if not np.array_equal(table["row"].to_numpy(), np.arange(len(table)) + ROW_OFFSET):
            raise contracts.ContractError("item_table.row must equal index + 2")
        self._index = {int(item): i for i, item in enumerate(self.item_ids.tolist())}
        self._hashtags = [list(v) for v in table["hashtags"]]
        self._cache: dict = {}

    @classmethod
    def local(cls, root: Path | None = None) -> "ItemStore":
        return cls(Layout(root or paths.stage_dir("items"), published=False))

    @classmethod
    def published(cls, shared_root: Path | None = None) -> "ItemStore":
        root = Path(shared_root) if shared_root else paths.shared_root()
        if root is None:
            raise FileNotFoundError("No shared store: set MMRR_SHARED_ROOT")
        return cls(Layout(root / "artifacts" / "ws3", published=True))

    def __len__(self) -> int:
        return len(self.item_ids)

    # ---------------------------------------------------------------- ids and rows
    def index(self, item_id: int) -> int:
        return self._index[int(item_id)]

    def row(self, item_id: int) -> int:
        position = self._index.get(int(item_id))
        return UNKNOWN if position is None else position + ROW_OFFSET

    def rows(self, item_ids, min_freq: int = 0, fold: int | None = None) -> np.ndarray:
        """Model rows; items with train frequency < min_freq (design 5.4 tau) share UNKNOWN."""
        freq = self.train_freq(fold)
        out = np.empty(len(item_ids), dtype=np.int64)
        for i, item in enumerate(item_ids):
            position = self._index.get(int(item))
            out[i] = UNKNOWN if position is None or freq[position] < min_freq else position + ROW_OFFSET
        return out

    # ---------------------------------------------------------------- features
    def _check(self, directory: Path, item_ids: np.ndarray, meta: dict, fold: int | None) -> None:
        if not np.array_equal(item_ids, self.item_ids):
            raise contracts.ContractError(f"{directory}: item_ids differ from the item table")
        if meta.get("fold") != fold:
            raise contracts.ContractError(f"{directory}: fold {meta.get('fold')!r} != requested {fold!r}")

    def vectors(self, name: str, fold: int | None = None, padded: bool = False) -> np.ndarray:
        key = ("vectors", name, fold)
        if key not in self._cache:
            directory = self.layout.vectors(name, fold)
            item_ids, vectors, meta = contracts.read_vectors(directory)
            self._check(directory, item_ids, meta, fold)
            self._cache[key] = vectors.astype(np.float32, copy=False)
        vectors = self._cache[key]
        if not padded:
            return vectors
        return np.concatenate([np.zeros((ROW_OFFSET, vectors.shape[1]), dtype=np.float32), vectors])

    def vector_meta(self, name: str, fold: int | None = None) -> dict:
        return contracts.read_vectors(self.layout.vectors(name, fold))[2]

    def semantic_ids(self, name: str = "aligned_v1", fold: int | None = None) -> np.ndarray:
        key = ("sid", name, fold)
        if key not in self._cache:
            directory = self.layout.semantic_ids(name, fold)
            item_ids, codes, meta = contracts.read_semantic_ids(directory)
            self._check(directory, item_ids, meta, fold)
            self._cache[key] = codes.astype(np.int64)
        return self._cache[key]

    def codebooks(self, name: str = "aligned_v1", fold: int | None = None) -> np.ndarray:
        return np.load(self.layout.semantic_ids(name, fold) / "codebooks.npy")

    def hashtags(self, item_id: int) -> list[str]:
        position = self._index.get(int(item_id))
        return [] if position is None else list(self._hashtags[position])

    def hashtag_vocab(self) -> list[str]:
        import json

        return json.loads((self.layout.hashtags() / "vocab.json").read_text(encoding="utf-8"))

    def hashtag_bow(self):
        """Binary (N, V) CSR bag of words in item_ids order; column 0 = UNK."""
        from scipy import sparse

        directory = self.layout.hashtags()
        if not np.array_equal(np.load(directory / "item_ids.npy"), self.item_ids):
            raise contracts.ContractError(f"{directory}: item_ids differ from the item table")
        return sparse.load_npz(directory / "bow.npz")

    def train_freq(self, fold: int | None = None) -> np.ndarray:
        column = "train_freq" if fold is None else f"train_freq_fold{fold}"
        return self.table[column].to_numpy(dtype=np.int64)
