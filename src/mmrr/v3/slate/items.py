"""Item features the slate rules need, aligned by raw item id.

- ``vectors``: WS3 aligned vectors (L2-normalised) for MMR similarity and ILD;
- ``level1``: first-level semantic id (dispersal key, cluster entropy), -1 when unknown;
- ``primary_tag``: id of the item's first hashtag (adjacent dispersal), -1 when the item has none;
- ``train_freq``: protocol-A training frequency (cold / low-frequency rules, popularity list).

Validation and test use the full (fold=None) WS3 artifacts, as the design doc requires.
"""
from __future__ import annotations

from dataclasses import dataclass
from pathlib import Path
from typing import Sequence

import numpy as np

from mmrr.artifacts import sha256
from mmrr.v3 import contracts, paths


@dataclass
class SlateItems:
    item_ids: np.ndarray        # (N,) sorted raw ids
    vectors: np.ndarray         # (N, d) float32, L2-normalised
    level1: np.ndarray          # (N,) int64
    primary_tag: np.ndarray     # (N,) int64
    train_freq: np.ndarray      # (N,) int64
    versions: dict

    def __post_init__(self):
        self.item_ids = np.asarray(self.item_ids, dtype=np.int64)
        contracts.validate_item_ids(self.item_ids)
        if np.any(np.diff(self.item_ids) <= 0):
            raise contracts.ContractError("slate items must be sorted by item id")
        n = len(self.item_ids)
        for name in ("vectors", "level1", "primary_tag", "train_freq"):
            if len(getattr(self, name)) != n:
                raise contracts.ContractError(f"slate items: {name} not aligned with item_ids")
        # one zero row at the end serves unknown items (similarity 0)
        self._vectors = np.concatenate([np.asarray(self.vectors, np.float32),
                                        np.zeros((1, self.vectors.shape[1]), np.float32)])
        self._level1 = np.append(np.asarray(self.level1, np.int64), -1)
        self._tag = np.append(np.asarray(self.primary_tag, np.int64), -1)
        self._freq = np.append(np.asarray(self.train_freq, np.int64), 0)
        self.catalog = frozenset(self.item_ids.tolist())

    def __len__(self) -> int:
        return len(self.item_ids)

    def rows(self, items: Sequence[int]) -> np.ndarray:
        """Row of each item in the feature arrays; unknown items map to the zero row ``N``."""
        items = np.asarray(items, dtype=np.int64)
        position = np.searchsorted(self.item_ids, items)
        clipped = np.minimum(position, len(self.item_ids) - 1)
        known = (position < len(self.item_ids)) & (self.item_ids[clipped] == items)
        return np.where(known, clipped, len(self.item_ids))

    def vec(self, rows: np.ndarray) -> np.ndarray:
        return self._vectors[rows]

    def l1(self, rows: np.ndarray) -> np.ndarray:
        return self._level1[rows]

    def tag(self, rows: np.ndarray) -> np.ndarray:
        return self._tag[rows]

    def freq(self, rows: np.ndarray) -> np.ndarray:
        return self._freq[rows]

    def popularity(self) -> list[int]:
        """Training popularity, most frequent first, ties by item id."""
        order = np.lexsort((self.item_ids, -self.train_freq))
        return [int(i) for i in self.item_ids[order]]

    # ---------------------------------------------------------------- loaders
    @classmethod
    def from_table(cls, table, vectors: np.ndarray, codes: np.ndarray, versions: dict | None = None) -> "SlateItems":
        tags = [list(v)[0] if len(v) else None for v in table["hashtags"]]
        vocab = {t: i for i, t in enumerate(sorted({t for t in tags if t}))}
        primary = np.array([vocab[t] if t else -1 for t in tags], dtype=np.int64)
        return cls(table["item_id"].to_numpy(np.int64), vectors, np.asarray(codes)[:, 0].astype(np.int64), primary,
                   table["train_freq"].to_numpy(np.int64), versions or {})

    @classmethod
    def published(cls, shared_root: Path | None = None, vectors: str = "aligned_v1",
                  semantic_ids: str = "aligned_v1") -> "SlateItems":
        """Full-data WS3 artifacts. Uses ``ItemStore`` when present, else reads the artifacts directly."""
        root = Path(shared_root) if shared_root else paths.shared_root()
        if root is None:
            raise FileNotFoundError("No shared store: set MMRR_SHARED_ROOT")
        ws3 = root / "artifacts" / "ws3"
        try:
            from mmrr.v3.items.store import ItemStore
        except ImportError:
            ItemStore = None
        if ItemStore is not None:
            store = ItemStore.published(root)
            table, vecs, codes = store.table, store.vectors(vectors), store.semantic_ids(semantic_ids)
        else:  # WS3 code not merged yet: same checks, done here
            import pandas as pd

            if vectors != "aligned_v1" or semantic_ids != "aligned_v1":
                raise KeyError("without ItemStore only aligned_v1 vectors and semantic ids are readable")
            for name in ("item_table", "vectors_aligned", "semantic_ids"):
                contracts.verify_published(ws3 / name)
            table = pd.read_parquet(ws3 / "item_table" / "item_table.parquet")
            ids = table["item_id"].to_numpy(np.int64)
            vec_ids, vecs, vec_meta = contracts.read_vectors(ws3 / "vectors_aligned")
            sid_ids, codes, sid_meta = contracts.read_semantic_ids(ws3 / "semantic_ids")
            for label, other, meta in (("vectors", vec_ids, vec_meta), ("semantic ids", sid_ids, sid_meta)):
                if not np.array_equal(other, ids):
                    raise contracts.ContractError(f"WS3 {label}: item_ids differ from the item table")
                if meta.get("fold") is not None:
                    raise contracts.ContractError(f"WS3 {label}: expected the full (fold=None) version")
        versions = {}
        for name in ("item_table", "vectors_aligned", "semantic_ids"):
            manifest = ws3 / name / "MANIFEST.json"
            if manifest.is_file():
                versions[name] = sha256(manifest)
        return cls.from_table(table, np.asarray(vecs, np.float32), codes,
                              {"vectors": vectors, "semantic_ids": semantic_ids, "manifest_sha256": versions})
