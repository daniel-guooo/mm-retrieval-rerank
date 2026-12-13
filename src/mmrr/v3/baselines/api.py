"""UserModel-style access to an exported neural baseline (design doc 4.3).

Mirrors ``mmrr.v3.user_model.api.UserModel`` (load / encode / score_all / topk /
item_embeddings, same ``UserState``) so retrieval code can use a WS2 baseline as a route or a lower bound. Inputs and
outputs use raw item ids and catalog order (``item_ids.npy`` in the model directory).
"""
from __future__ import annotations

from pathlib import Path

import numpy as np
import torch

from mmrr.v3.baselines import neural
from mmrr.v3.baselines.data import Catalog
from mmrr.v3.user_model.api import UserState  # same state type as the WS4 user model


class BaselineUserModel:
    def __init__(self, model, cfg: dict, catalog: Catalog):
        self.model, self.cfg, self.catalog = model, cfg, catalog
        self.history_len = int(cfg["history_len"])

    @classmethod
    def load(cls, path: Path, fold: int | None = None) -> "BaselineUserModel":
        if fold is not None:
            raise ValueError("WS2 baselines are trained on the full training split only")
        path = Path(path)
        model, cfg = neural.load(path)
        return cls(model, cfg, Catalog(np.load(path / "item_ids.npy")))

    def encode(self, histories: list[list[int]]) -> UserState:
        rows = [torch.as_tensor(self.catalog.rows(h)[-self.history_len:]) for h in histories]
        rows = [r[r > 0] if (r > 0).any() else r[-1:] for r in rows]
        with torch.inference_mode():
            short = self.model.state(rows).numpy()
        return UserState(short, short[:, None, :], [list(map(int, h)) for h in histories])

    def score_all(self, state: UserState) -> np.ndarray:
        """(B, N) dot-product scores in catalog order; history items are -inf."""
        table = self.model.item_embeddings().detach().numpy()
        bias = self.model.bias.detach().numpy()[1:]
        scores = state.short @ table.T + bias
        for b, history in enumerate(state.histories):
            rows = self.catalog.rows(history)
            scores[b, rows[rows > 0] - 1] = -np.inf
        return scores

    def topk(self, state: UserState, k: int) -> list[list[tuple[int, float]]]:
        """Top-k (item_id, score) per user, ties broken by item id, history excluded."""
        scores = self.score_all(state)
        out = []
        for row in scores:
            order = np.lexsort((self.catalog.item_ids, -row))[:k]
            out.append([(int(self.catalog.item_ids[i]), float(row[i])) for i in order if np.isfinite(row[i])])
        return out

    def item_embeddings(self) -> np.ndarray:
        return self.model.item_embeddings().detach().numpy().astype(np.float32)
