"""UserModel API (design doc 4.3) over an exported WS4 run.

    from mmrr.v3.user_model.api import UserModel
    model = UserModel.load(path)                 # path = run dir or published artifact; fold None = full
    state = model.encode([[12, 7, 301], [5]])    # raw item ids, oldest -> newest
    scores = model.score_all(state)              # (B, N) aligned with model.item_ids
    top = model.topk(state, 300)                 # [(item_id, score), ...] per user, ties by item id

Inference needs only the exported ``model.pt`` (Transformer weights plus the materialised item table),
so consumers do not need the CLIP cache or WS3 vectors. CPU only; no CUDA dependency.
"""
from __future__ import annotations

import json
from dataclasses import dataclass
from pathlib import Path

import numpy as np
import torch
from torch import nn

from mmrr.artifacts import sha256
from mmrr.v3.user_model.data import FIRST_ITEM, Catalog, history_tokens
from mmrr.v3.user_model.model import SeqUserModel


@dataclass
class UserState:
    short: np.ndarray          # (B, d) last-position hidden state
    interests: np.ndarray      # (B, K, d) multi-interest vectors (K = 1 copy of short without a head)
    histories: list[list[int]]


class FixedTable(nn.Module):
    """Stands in for the item encoder at inference: returns the exported table (n_rows, d)."""

    def __init__(self, table: torch.Tensor):
        super().__init__()
        self.register_buffer("table", table)
        self.n_rows = table.shape[0]

    def forward(self, id_keep=None):
        return self.table


def _fold_dir(path: Path, fold: int | None) -> Path:
    path = Path(path)
    name = "full" if fold is None else f"fold{fold}"
    if (path / name / "model.pt").exists():
        return path / name
    if (path / "model.pt").exists():
        config = json.loads((path / "config.json").read_text(encoding="utf-8"))
        if config.get("fold") != fold:
            raise ValueError(f"{path} holds fold {config.get('fold')}, not {fold}")
        return path
    raise FileNotFoundError(f"no user model for fold {fold} under {path}")


class UserModel:
    def __init__(self, network: SeqUserModel, catalog: Catalog, config: dict, meta: dict, directory: Path):
        self.network = network.eval()
        self.catalog = catalog
        self.item_ids = catalog.item_ids
        self.config = config
        self.meta = meta
        self.directory = directory
        self.history_len = int(config["history_len"])
        self.exclude_history = bool(config.get("exclude_history", True))
        self.fold = config.get("fold")
        with torch.no_grad():
            self._table = network.encoder()
            self._items = network.out_table(self._table)[FIRST_ITEM:].contiguous()

    @classmethod
    def load(cls, path, fold: int | None = None, *, verify: bool = True,
             expected_item_ids_sha256: str | None = None) -> "UserModel":
        directory = _fold_dir(Path(path), fold)
        meta = json.loads((directory / "meta.json").read_text(encoding="utf-8"))
        config = json.loads((directory / "config.json").read_text(encoding="utf-8"))
        if meta.get("fold") != fold:
            raise ValueError(f"{directory}: meta says fold {meta.get('fold')}, asked for {fold}")
        if verify:
            for name, digest in meta.get("sha256", {}).items():
                if sha256(directory / name) != digest:
                    raise ValueError(f"{directory}/{name}: checksum mismatch")
        if expected_item_ids_sha256 is not None and sha256(directory / "item_ids.npy") != expected_item_ids_sha256:
            raise ValueError(f"{directory}: item_ids.npy differs from the expected catalog")
        blob = torch.load(directory / "model.pt", map_location="cpu", weights_only=False)
        arch = blob["arch"]
        network = SeqUserModel(FixedTable(blob["item_table"].float()), width=arch["width"], layers=arch["layers"],
                               heads=arch["heads"], ffn_mult=arch["ffn_mult"], dropout=arch["dropout"],
                               max_len=arch["max_len"], interest_heads=arch["interest_heads"],
                               aux_codebook=arch["aux_codebook"], normalize=arch.get("normalize", False))
        network.load_state_dict({**blob["state"], "encoder.table": blob["item_table"].float()})
        catalog = Catalog(np.load(directory / "item_ids.npy"))
        return cls(network, catalog, config, meta, directory)

    # -- design doc 4.3
    def encode(self, histories, batch_size: int = 1024) -> UserState:
        histories = [[int(i) for i in h] for h in histories]
        shorts, interests = [], []
        with torch.no_grad():
            for lo in range(0, len(histories), batch_size):
                tokens, lengths = history_tokens(histories[lo:lo + batch_size], self.catalog, self.history_len)
                short, inter = self.network.encode(torch.as_tensor(tokens), torch.as_tensor(lengths), self._table)
                shorts.append(short.numpy())
                interests.append(inter.numpy())
        d = self._items.shape[1]
        k = self.network.interest.k if self.network.interest is not None else 1
        return UserState(np.concatenate(shorts) if shorts else np.zeros((0, d), np.float32),
                         np.concatenate(interests) if interests else np.zeros((0, k, d), np.float32),
                         histories)

    def _mask(self, scores: np.ndarray, histories, exclude: bool) -> np.ndarray:
        if exclude:
            for row, history in enumerate(histories):
                seen = self.catalog.rows(history) - FIRST_ITEM
                scores[row, seen[seen >= 0]] = -np.inf
        return scores

    def score_all(self, state: UserState, exclude_history: bool | None = None) -> np.ndarray:
        """(B, N) dot-product scores over ``item_ids``; watched items are -inf unless disabled."""
        exclude = self.exclude_history if exclude_history is None else exclude_history
        scores = state.short @ self._items.numpy().T
        return self._mask(scores.astype(np.float32), state.histories, exclude)

    def score_interests(self, state: UserState, exclude_history: bool | None = None) -> np.ndarray:
        """(B, K, N) scores of every interest vector (the multi route)."""
        exclude = self.exclude_history if exclude_history is None else exclude_history
        scores = np.einsum("bkd,nd->bkn", state.interests, self._items.numpy()).astype(np.float32)
        if exclude:
            for row, history in enumerate(state.histories):
                seen = self.catalog.rows(history) - FIRST_ITEM
                scores[row, :, seen[seen >= 0]] = -np.inf
        return scores

    def item_embeddings(self) -> np.ndarray:
        """(N, d) output-side item vectors aligned with ``item_ids`` (also the input-side table)."""
        return self._items.numpy().copy()

    # -- helpers for routes and evaluation
    def topk(self, state: UserState, k: int, exclude_history: bool | None = None) -> list[list[tuple[int, float]]]:
        scores = self.score_all(state, exclude_history)
        return [top_items(row, self.item_ids, k) for row in scores]

    def rank_of(self, state: UserState, targets, exclude_history: bool | None = None) -> np.ndarray:
        """1-based full-catalog rank of each target (ties by item id); len(item_ids) + 1 if unknown."""
        scores = self.score_all(state, exclude_history)
        out = np.empty(len(targets), dtype=np.int64)
        for row, target in enumerate(targets):
            index = int(self.catalog.rows([target])[0]) - FIRST_ITEM
            if index < 0:
                out[row] = len(self.item_ids) + 1
                continue
            own = scores[row, index]
            out[row] = 1 + int((scores[row] > own).sum()) + int((scores[row, :index] == own).sum())
        return out


def top_items(scores: np.ndarray, item_ids: np.ndarray, k: int) -> list[tuple[int, float]]:
    """Top-k (item_id, score) by score desc, then item id asc (``item_ids`` sorted); -inf dropped."""
    k = min(k, len(scores))
    if k <= 0:
        return []
    threshold = -np.partition(-scores, k - 1)[k - 1]
    above = np.flatnonzero(scores > threshold)
    ties = np.flatnonzero(scores == threshold)
    chosen = np.concatenate([above, ties[:k - len(above)]])
    order = chosen[np.lexsort((item_ids[chosen], -scores[chosen]))]
    return [(int(item_ids[i]), float(scores[i])) for i in order if np.isfinite(scores[i])]
