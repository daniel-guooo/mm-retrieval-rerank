"""User-model backends for retrieval.

Retrieval needs only what WS4's ``UserModel`` offers (design doc 4.3): ``item_ids``, ``encode``,
``score_all`` (history masked to -inf), ``score_interests`` and ``item_embeddings``.
``load_user_backend`` returns the WS4 model when ``kind == "ws4"``; ``kind == "v2_tower"`` wraps a V2
two-tower checkpoint as a stand-in (the seq route of design doc 13.8 before WS4 publishes). The V2
tower has no interest head, so its K interest vectors are the mean tower embeddings of the history
items in the user's K largest first-level semantic-ID clusters (ties: most recent first).
"""
from __future__ import annotations

from dataclasses import dataclass
from pathlib import Path

import numpy as np


@dataclass
class UserState:
    """Same fields as ``mmrr.v3.user_model.api.UserState``."""
    short: np.ndarray
    interests: np.ndarray
    histories: list[list[int]]


class V2TowerBackend:
    """V2 two-tower (history 5) as a stand-in user model; vectors are L2-normalised (cosine scores)."""

    def __init__(self, checkpoint: Path, index: Path, codes: np.ndarray | None = None, n_interests: int = 4):
        import torch

        from mmrr.artifacts import load_json
        from mmrr.models.two_tower import FIRST_ITEM, TwoTower

        meta = load_json(Path(checkpoint) / "two_tower.json")
        state = torch.load(Path(checkpoint) / "two_tower.pt", map_location="cpu", weights_only=True)
        self.model = TwoTower(**meta["model"]).eval()
        self.model.load_state_dict(state["state"])
        self.meta = meta
        self.fold = None if meta.get("holdout_fold") is None else int(meta["holdout_fold"]) - 1
        self.item_ids = np.load(Path(index) / "item_ids.npy")
        self.vectors = np.load(Path(index) / "video_embeddings.npy").astype(np.float32)
        self.eligible = np.load(Path(index) / "eligible.npy")
        self.length = int(meta["model"]["length"])
        self.first = FIRST_ITEM
        self.codes = codes
        self.k = n_interests
        self._lookup = np.full(int(self.item_ids.max()) + 1, -1, dtype=np.int64)
        self._lookup[self.item_ids] = np.arange(len(self.item_ids))
        self._table = torch.from_numpy(np.pad(self.vectors, ((FIRST_ITEM, 0), (0, 0))))
        self._valid = torch.from_numpy(np.pad(self.eligible, (FIRST_ITEM, 0)))

    def positions(self, items) -> np.ndarray:
        items = np.asarray(items, dtype=np.int64)
        out = np.full(len(items), -1, dtype=np.int64)
        ok = (items >= 0) & (items < len(self._lookup))
        out[ok] = self._lookup[items[ok]]
        return out

    def encode(self, histories, batch_size: int = 1024) -> UserState:
        import torch

        histories = [[int(i) for i in h] for h in histories]
        shorts = []
        for lo in range(0, len(histories), batch_size):
            chunk = histories[lo:lo + batch_size]
            tokens = np.zeros((len(chunk), self.length), dtype=np.int64)
            for row, history in enumerate(chunk):
                pos = self.positions(history[-self.length:])
                pos = pos[pos >= 0] + self.first
                tokens[row, :len(pos)] = pos
            tokens = torch.from_numpy(tokens)
            with torch.inference_mode():
                users, valid = self.model.users(self._table[tokens], self._valid[tokens] & (tokens > 0))
            shorts.append(np.where(valid.numpy()[:, None], users.numpy(), 0.0).astype(np.float32))
        short = np.concatenate(shorts) if shorts else np.zeros((0, self.vectors.shape[1]), np.float32)
        return UserState(short, self._interests(histories, short), histories)

    def _interests(self, histories, short) -> np.ndarray:
        out = np.repeat(short[:, None, :], self.k, axis=1)
        if self.codes is None:
            return out
        for row, history in enumerate(histories):
            pos = self.positions(history)
            pos = pos[pos >= 0]
            if not len(pos):
                continue
            clusters = self.codes[pos]
            values, counts = np.unique(clusters, return_counts=True)
            last_seen = {int(c): i for i, c in enumerate(clusters)}
            ranked = sorted(values.tolist(), key=lambda c: (-counts[values.tolist().index(c)], -last_seen[c]))
            for slot, cluster in enumerate(ranked[:self.k]):
                vec = self.vectors[pos[clusters == cluster]].mean(axis=0)
                norm = np.linalg.norm(vec)
                if norm > 0:
                    out[row, slot] = vec / norm
        return out

    def _mask(self, scores: np.ndarray, histories) -> np.ndarray:
        scores[..., ~self.eligible] = -np.inf
        for row, history in enumerate(histories):
            pos = self.positions(history)
            scores[row, ..., pos[pos >= 0]] = -np.inf
        return scores

    def score_all(self, state: UserState, exclude_history: bool = True) -> np.ndarray:
        scores = (state.short @ self.vectors.T).astype(np.float32)
        return self._mask(scores, state.histories) if exclude_history else scores

    def score_interests(self, state: UserState, exclude_history: bool = True) -> np.ndarray:
        scores = np.einsum("bkd,nd->bkn", state.interests, self.vectors).astype(np.float32)
        if not exclude_history:
            return scores
        scores[..., ~self.eligible] = -np.inf
        for row, history in enumerate(state.histories):
            pos = self.positions(history)
            scores[row, :, pos[pos >= 0]] = -np.inf
        return scores

    def item_embeddings(self) -> np.ndarray:
        return self.vectors.copy()


def load_user_backend(kind: str, path: Path, fold: int | None, codes: np.ndarray | None = None,
                      n_interests: int = 4):
    """``kind``: ``ws4`` (published WS4 artifact or run dir) or ``v2_tower`` (dir with fold subdirs)."""
    path = Path(path)
    if kind == "ws4":
        from mmrr.v3.user_model.api import UserModel

        return UserModel.load(path, fold=fold)
    if kind == "v2_tower":
        sub = path / ("full" if fold is None else f"fold{fold}")
        backend = V2TowerBackend(sub / "checkpoint", sub / "index", codes, n_interests)
        if backend.fold != fold:
            raise ValueError(f"{sub}: tower holds fold {backend.fold}, asked for {fold}")
        return backend
    raise ValueError(f"unknown user backend kind {kind!r}")
