"""Pre-ranker ``Scorer`` for WS7's ``recommend()``: ``score(state, pools) -> [np.ndarray]`` aligned with pool.items.

serve.json::

    "prerank": {"factory": "mmrr.v3.prerank.serving:scorer", "path": "shared:artifacts/ws5/prerank_v1"}
"""
from __future__ import annotations

from pathlib import Path

import numpy as np
import torch

from mmrr.v3.prerank.data import positions_of
from mmrr.v3.prerank.run import load_model


def _resolve(spec_path: str) -> Path:
    try:
        from mmrr.v3.serve import resolve

        return resolve(spec_path)
    except ImportError:
        return Path(spec_path)


class PreRankScorer:
    def __init__(self, model, routes, item_ids, item_emb, train_freq):
        self.model = model.eval()
        self.routes = list(routes)
        self.item_ids = np.asarray(item_ids)
        self.item_emb = np.asarray(item_emb, dtype=np.float32)
        self.log_freq = np.log1p(np.asarray(train_freq, dtype=np.float32))

    def _ranks(self, pool) -> np.ndarray:
        n = len(pool.items)
        out = np.zeros((len(self.routes), n), dtype=np.float32)
        names = getattr(pool, "route_names", None)
        matrix = getattr(pool, "rank_matrix", None)
        for j, route in enumerate(self.routes):
            if names is not None and matrix is not None:
                if route in names:
                    out[j] = matrix[names.index(route)]
                continue
            values = (getattr(pool, "route_ranks", None) or {}).get(route)
            if values is not None:
                out[j] = [0 if v is None else v for v in values]
        return out

    def score(self, state, pools) -> list[np.ndarray]:
        results = []
        with torch.inference_mode():
            for row, pool in enumerate(pools):
                ids = np.asarray(pool.items, dtype=np.int64)
                pos = positions_of(ids, self.item_ids)
                known = pos >= 0
                safe = np.where(known, pos, 0)
                items = torch.from_numpy(self.item_emb[safe][None])
                short = torch.from_numpy(np.asarray(state.short[row:row + 1], dtype=np.float32))
                ranks = torch.from_numpy(self._ranks(pool)[None])
                log_freq = torch.from_numpy(np.where(known, self.log_freq[safe], 0.0)[None].astype(np.float32))
                scores = self.model(short, items, ranks, log_freq).numpy()[0].astype(np.float64)
                floor = scores[known].min() - 1.0 if known.any() else 0.0
                results.append(np.where(known, scores, floor))      # unknown items last, still finite
        return results


def scorer(spec: dict, context) -> PreRankScorer:
    user_model = getattr(context, "user_model", None)
    if user_model is None:
        raise RuntimeError("the pre-ranker needs the WS4 user model (serve.json user_model)")
    from mmrr.v3.items.store import ItemStore

    model, blob = load_model(_resolve(spec["path"]) / "model_full.pt")
    store = ItemStore.published()
    if not np.array_equal(np.asarray(user_model.item_ids), store.item_ids):
        raise ValueError("user model item_ids differ from the WS3 item table")
    return PreRankScorer(model, blob["routes"], store.item_ids, user_model.item_embeddings(), store.train_freq())
