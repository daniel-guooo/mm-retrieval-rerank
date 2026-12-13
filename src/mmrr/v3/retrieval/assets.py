"""Everything one fold's retrieval reads, loaded once: user model, item features, behaviour graph.

``fold=None`` is the full version (validation, test, serving). ``fold=k`` is used only for the
training users of fold ``k`` and holds nothing learnt from them: the fold-``k`` user model, WS3
aligned vectors and semantic IDs, ``train_freq_fold{k}`` and a behaviour graph without their histories.
"""
from __future__ import annotations

from dataclasses import dataclass, field
from pathlib import Path
from typing import Any

import numpy as np

from mmrr.v3 import paths
from mmrr.v3.retrieval.behavior import BehaviorGraph


@dataclass
class ItemFeatures:
    item_ids: np.ndarray            # (N,) ascending
    vectors: np.ndarray             # (N, d) aligned content vectors (L2-normalised)
    codes: np.ndarray               # (N, levels) semantic IDs
    train_freq: np.ndarray          # (N,)
    fold: int | None
    clip: np.ndarray | None = None  # (N, 512) raw CLIP fusion vectors (ablation route only)
    sources: dict = field(default_factory=dict)   # extra item vectors for the cold route, by name

    def source(self, name: str) -> np.ndarray:
        """Named (N, d) L2-normalised vectors: the fold's aligned vectors or a loaded extra source."""
        if name in (None, "aligned", "aligned_v1"):
            return self.vectors
        if name not in self.sources:
            raise KeyError(f"item source {name!r} not loaded (load_item_features(sources=...))")
        return self.sources[name]


CLIP_SOURCES = ("text_clip", "cover_clip", "fusion_clip")


def hashtag_vectors(bow) -> np.ndarray:
    """Dense tf-idf rows of the hashtag bag of words (column 0 = UNK dropped), L2-normalised."""
    matrix = bow[:, 1:].astype(np.float32).toarray()
    df = matrix.sum(axis=0)
    idf = np.log((1 + len(matrix)) / (1 + df)) + 1
    matrix *= idf[None, :]
    norm = np.linalg.norm(matrix, axis=1, keepdims=True)
    return np.divide(matrix, norm, out=np.zeros_like(matrix), where=norm > 0)


def load_item_features(fold: int | None, vectors: str = "aligned_v1", semantic_ids: str = "aligned_v1",
                       with_clip: bool = False, shared_root: Path | None = None,
                       sources: tuple[str, ...] = ()) -> ItemFeatures:
    """Read WS3's published artifacts through ``ItemStore.published()``.

    ``sources`` adds cold-route similarity inputs: ``text_clip`` / ``cover_clip`` / ``fusion_clip`` (raw CLIP,
    no behaviour, no folds) and ``hashtags`` (tf-idf hashtag vectors).
    """
    try:
        from mmrr.v3.items.store import ItemStore
    except ImportError:  # WS3 code not merged: read the published directories directly
        ItemStore = None
    if ItemStore is None:
        return _load_direct(fold, with_clip, shared_root)
    store = ItemStore.published(shared_root)
    clip = store.vectors("fusion_clip") if with_clip else None
    extra = {}
    for name in sources:
        if name in (None, "aligned", "aligned_v1"):
            continue
        if name in CLIP_SOURCES:
            extra[name] = store.vectors(name)
        elif name == "hashtags":
            extra[name] = hashtag_vectors(store.hashtag_bow())
        else:
            raise KeyError(f"unknown item source {name!r}")
    return ItemFeatures(store.item_ids, store.vectors(vectors, fold), store.semantic_ids(semantic_ids, fold),
                        store.train_freq(fold), fold, clip, extra)


def _load_direct(fold, with_clip, shared_root) -> ItemFeatures:
    import pandas as pd

    from mmrr.v3 import contracts

    root = (Path(shared_root) if shared_root else paths.shared_root()) / "artifacts" / "ws3"
    for name in ("item_table", "vectors_aligned", "semantic_ids") + (("vectors_clip",) if with_clip else ()):
        contracts.verify_published(root / name)
    table = pd.read_parquet(root / "item_table" / "item_table.parquet")
    item_ids = table["item_id"].to_numpy(np.int64)
    sub = "" if fold is None else f"fold{fold}"
    ids_v, vectors, meta_v = contracts.read_vectors(root / "vectors_aligned" / sub)
    ids_s, codes, meta_s = contracts.read_semantic_ids(root / "semantic_ids" / sub)
    for ids, meta in ((ids_v, meta_v), (ids_s, meta_s)):
        if not np.array_equal(ids, item_ids) or meta.get("fold") != fold:
            raise contracts.ContractError("WS3 artifact item_ids or fold differ from the item table")
    freq = table["train_freq" if fold is None else f"train_freq_fold{fold}"].to_numpy(np.int64)
    clip = None
    if with_clip:
        ids_c, clip, _ = contracts.read_vectors(root / "vectors_clip" / "fusion_clip")
        if not np.array_equal(ids_c, item_ids):
            raise contracts.ContractError("CLIP vectors item_ids differ from the item table")
    return ItemFeatures(item_ids, vectors.astype(np.float32), codes.astype(np.int64), freq, fold, clip)


def train_sequences(data_root: Path | None = None, dataset: str = "microlens"):
    from mmrr.v3.data.queries import read_split

    return read_split(Path(data_root) if data_root else paths.DATA_ROOT, dataset, "train")


@dataclass
class FoldAssets:
    fold: int | None
    items: ItemFeatures
    backend: Any
    graph: BehaviorGraph
    extra: dict = field(default_factory=dict)   # ablation-only backends, e.g. {"two_tower": V2TowerBackend}

    def __post_init__(self):
        ids = self.items.item_ids
        if not np.array_equal(np.asarray(self.backend.item_ids), ids):
            raise ValueError("user model item_ids differ from the WS3 item table")
        self._lookup = np.full(int(ids.max()) + 1, -1, dtype=np.int64)
        self._lookup[ids] = np.arange(len(ids))

    def item_embeddings(self) -> np.ndarray:
        if "_emb" not in self.extra:
            self.extra["_emb"] = np.asarray(self.backend.item_embeddings(), dtype=np.float32)
        return self.extra["_emb"]

    def item_embeddings_t(self, torch: bool = False):
        """(d, N) C-contiguous transpose of ``item_embeddings`` (as a torch tensor sharing memory if ``torch``);
        torch.mm on it is the fastest single-request product on CPU."""
        if "_emb_t" not in self.extra:
            import torch as _torch

            self.extra["_emb_t"] = np.ascontiguousarray(self.item_embeddings().T)
            self.extra["_emb_t_torch"] = _torch.from_numpy(self.extra["_emb_t"])
        return self.extra["_emb_t_torch"] if torch else self.extra["_emb_t"]

    @property
    def n_items(self) -> int:
        return len(self.items.item_ids)

    def positions(self, items) -> np.ndarray:
        items = np.asarray(items, dtype=np.int64)
        out = np.full(len(items), -1, dtype=np.int64)
        ok = (items >= 0) & (items < len(self._lookup))
        out[ok] = self._lookup[items[ok]]
        return out


def build_graph(item_ids: np.ndarray, sequences, fold: int | None, assignment: dict | None) -> BehaviorGraph:
    lookup = np.full(int(item_ids.max()) + 1, -1, dtype=np.int64)
    lookup[item_ids] = np.arange(len(item_ids))

    def positions(items):
        out = np.full(len(items), -1, dtype=np.int64)
        ok = items < len(lookup)
        out[ok] = lookup[items[ok]]
        return out

    if fold is not None and assignment is None:
        raise ValueError("a fold graph needs the user -> fold assignment")
    kept = (items for user, items in sequences if fold is None or assignment[user] != fold)
    return BehaviorGraph(kept, positions, len(item_ids))
