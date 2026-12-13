"""WS4 user-model signals for the ranker (design doc 8.1): per-candidate logit, catalog rank
percentile and best interest score, plus ID-embedding initialisation.

Raw user-model vectors are not used as ranker inputs: fold models are trained separately, so
their spaces are not comparable across folds. Scalar scores are.
"""
from __future__ import annotations

import numpy as np

from mmrr.v3 import contracts, paths
from mmrr.v3.ranker import features as F

DEFAULT_ARTIFACT = "user_model_idclip_v1_s2025"


def artifact_root(name: str | None = None):
    root = paths.artifact_dir("WS4", name or DEFAULT_ARTIFACT)
    contracts.verify_published(root)
    return root


class WS4UserModel:
    name = "ws4"

    def __init__(self, model, item_ids: np.ndarray):
        if not np.array_equal(np.asarray(model.item_ids), np.asarray(item_ids)):
            raise contracts.ContractError("user model and item store use different item ids")
        self.model = model
        self.item_ids = np.asarray(item_ids)
        self.items = np.ascontiguousarray(model.item_embeddings(), dtype=np.float32)   # (N, d), read once

    @classmethod
    def load(cls, fold: int | None, item_ids: np.ndarray, artifact: str | None = None) -> "WS4UserModel":
        from mmrr.v3.user_model.api import UserModel

        model = UserModel.load(artifact_root(artifact), fold=fold)
        if model.fold != fold:
            raise contracts.ContractError(f"user model fold {model.fold} != {fold}")
        return cls(model, item_ids)

    def histories(self, history_rows: np.ndarray) -> list[list[int]]:
        return [[int(self.item_ids[r - F.ROW_OFFSET]) for r in row if r >= F.ROW_OFFSET] for row in history_rows]

    def signals(self, history_rows: np.ndarray, cand_rows: np.ndarray, state=None):
        """(B, N) catalog scores (``score_all(state, exclude_history=False)``) and (B, C) best-interest
        scores. ``state``: the request's UserState when the caller already encoded it (serving)."""
        if state is None:
            state = self.model.encode(self.histories(history_rows))
        scores = self.model.score_all(state, exclude_history=False)    # the user model's own catalog scores
        cand = np.clip(cand_rows - F.ROW_OFFSET, 0, len(self.item_ids) - 1)
        interest = np.einsum("bkd,bcd->bkc", state.interests, self.items[cand]).max(axis=1)
        return scores.astype(np.float32, copy=False), interest.astype(np.float32)


def id_initialisation(item_ids: np.ndarray, artifact: str | None = None, fold: int | None = None) -> "torch.Tensor":  # noqa: F821
    """(N + 2, d) ID table from a user model's item embeddings (PAD and UNKNOWN rows zero): the full model,
    or the fold-k model for a cross-fitted run that leaves fold k out (the full model saw fold k's targets)."""
    import torch

    from mmrr.v3.user_model.api import UserModel

    model = UserModel.load(artifact_root(artifact), fold=fold)
    if not np.array_equal(np.asarray(model.item_ids), np.asarray(item_ids)):
        raise contracts.ContractError("user model and item store use different item ids")
    table = model.item_embeddings().astype(np.float32)
    table = table / max(float(np.linalg.norm(table, axis=1).mean()), 1e-6) * 0.1
    return torch.from_numpy(np.concatenate([np.zeros((F.ROW_OFFSET, table.shape[1]), np.float32), table]))
