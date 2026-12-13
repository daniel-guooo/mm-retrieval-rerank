"""Frozen V2 as the fallback tier of V3 serving (design doc 9.3).

- ``retrieve``: V2 three-route retrieval (CLIP content + co-visit + transition, RRF 60, Top-400),
  used when the V3 user model is unavailable;
- ``score_din``: the frozen E2 DIN (``din-tower``), used when the V3 ranker is unavailable;
- ``score_lightgbm``: the Top-400 LightGBM ranker, used when DIN fails (optional: needs its model).

V2 models read at most ``history_length`` (5) recent items; longer V3 histories are cut here.
For a pool that did not come from V2 retrieval, the V2 route scores, ranks and RRF order DIN expects
are recomputed for exactly the pool's items, so DIN can still rank a V3 pool.
"""
from __future__ import annotations

from pathlib import Path

import numpy as np

from mmrr.v3.slate.types import Pool

V2_POOL_VERSION = "v2-hybrid-400"
LOAD_ERRORS = (ValueError, RuntimeError, OSError, KeyError, TypeError, EOFError, ImportError)


class V2Backend:
    def __init__(self, dataset: str, cache: Path, v2_config: Path, *, interest: Path | None = None,
                 towers: Path | None = None, lightgbm: Path | None = None, k: int = 400):
        from mmrr.data.loaders import read_interactions
        from mmrr.multiroute import V2_METHODS
        from mmrr.ranker import ClipFeatures
        from mmrr.retrieval_v2 import CandidateSearch
        from mmrr.tower import TowerCatalog
        from mmrr.v2_config import load_config

        self.dataset, self.k = dataset, int(k)
        config = load_config(v2_config)
        self.length = int(config["history_length"])
        self.settings = config["retrieval"]
        catalog = TowerCatalog.load(dataset, cache)
        training = dict(read_interactions(dataset, "train"))
        self.search = CandidateSearch(catalog, training, None, "v2-hybrid", self.settings)
        self.routes = V2_METHODS["v2-hybrid"]
        self.catalog = self.search.catalog
        self.popularity = list(self.search.fallback)
        self.errors: list[str] = []
        self.din = self.din_version = None
        self.lightgbm = self.lightgbm_version = None
        clip = None
        if interest is not None or lightgbm is not None:
            try:
                clip = ClipFeatures.from_cache(cache)
            except LOAD_ERRORS:
                self.errors.append("v2_features_unavailable")
        self.clip = clip
        if interest is not None and clip is not None:
            try:
                from mmrr.ranker_v2 import InterestScorer

                din = InterestScorer(dataset, cache, clip, Path(interest), None if towers is None else Path(towers),
                                     catalog=catalog)
                if din.length != self.length:
                    raise ValueError("DIN history length differs from the V2 retrieval config")
                self.din, self.din_version = din, f"v2-din:{din.training['model_sha256'][:12]}"
            except LOAD_ERRORS:
                self.errors.append("v2_din_unavailable")
        if lightgbm is not None and clip is not None:
            try:
                from mmrr.ranker import load_lightgbm

                booster, meta = load_lightgbm(dataset, clip, Path(lightgbm))
                self.lightgbm, self.lightgbm_version = (booster, meta), f"lightgbm:{meta['model_sha256'][:12]}"
            except (*LOAD_ERRORS, Exception):  # LightGBMError does not subclass the common errors
                self.errors.append("lightgbm_unavailable")

    # ---------------------------------------------------------------- retrieval
    def _seq(self, history):
        from mmrr.data.schema import Sequence

        return Sequence("v3-serve", [int(i) for i in history if int(i) in self.catalog][-self.length:], 0)

    def retrieve(self, history) -> Pool:
        row = next(self.search.records([self._seq(history)], self.k))
        return Pool(row["candidates"], row["route_scores"], row["route_ranks"], row["scores"], version=V2_POOL_VERSION)

    def v2_row(self, history, pool) -> tuple[dict, np.ndarray]:
        """V2 manifest row for the pool's items (RRF order) and the map back to pool order."""
        seq = self._seq(history)
        if getattr(pool, "version", "") == V2_POOL_VERSION and pool.scores is not None:
            row = {"user": seq.user, "history": seq.history, "target": None, "candidates": list(pool.items),
                   "scores": list(pool.scores), "route_scores": pool.route_scores, "route_ranks": pool.route_ranks}
            return row, np.arange(len(pool.items))
        from mmrr.multiroute import TOWER_ROUTES, reciprocal_rank_scores

        routes = {"covisit": self.search.behavior.retrieve(seq.history, "covisit", self.k),
                  "transition": self.search.behavior.retrieve(seq.history, "transition", self.k)}
        routes["clip"] = next(self.search.content_routes([seq], self.k, 1))
        routes = {name: routes[name] for name in self.routes}
        rrf = reciprocal_rank_scores(routes.values(), [self.settings["weights"][n] for n in routes],
                                     self.settings["rrf_constant"])
        items = np.asarray(pool.items, dtype=np.int64)
        fused = np.array([rrf.get(int(i), 0.0) for i in items])
        order = np.lexsort((items, -fused))
        ranked = [int(i) for i in items[order]]
        ranks = {n: {item: r for r, item in enumerate(route, 1)} for n, route in routes.items()}
        row = {"user": seq.user, "history": seq.history, "target": None, "candidates": ranked,
               "scores": [float(fused[i]) for i in order],
               "route_scores": {n: [routes[n].get(i) if n in routes else None for i in ranked] for n in TOWER_ROUTES},
               "route_ranks": {n: [ranks[n].get(i) if n in ranks else None for i in ranked] for n in TOWER_ROUTES}}
        return row, order

    # ---------------------------------------------------------------- ranking
    def score_din(self, history, pool) -> np.ndarray:
        if self.din is None:
            raise RuntimeError("V2 DIN not loaded")
        import torch

        from mmrr.cover_features import cover_similarities
        from mmrr.ranker_v2 import add_tower_features, ranking_inputs

        row, order = self.v2_row(history, pool)
        din = self.din
        with torch.inference_mode():
            hist, items, features = ranking_inputs([row], din.clip, self.search.behavior, din.length)
            if din.tower:
                features = add_tower_features(din.tower, hist, items, features)
            if din.cover_vectors is not None:
                features = np.concatenate((features, cover_similarities(din.cover_vectors, hist, items)), axis=-1)
            logits = din.model(torch.from_numpy(hist).long(), torch.from_numpy(items).long(),
                               torch.from_numpy(features)).numpy()[0]
        return self._back(logits, order)

    def score_lightgbm(self, history, pool) -> np.ndarray:
        if self.lightgbm is None:
            raise RuntimeError("LightGBM not loaded")
        from mmrr.ranker import rank_features

        booster, _ = self.lightgbm
        row, order = self.v2_row(history, pool)
        return self._back(booster.predict(rank_features(row, self.clip, self.search.behavior), num_threads=1), order)

    @staticmethod
    def _back(values, order) -> np.ndarray:
        out = np.empty(len(order), dtype=np.float64)
        out[order] = np.asarray(values, dtype=np.float64)
        if not np.isfinite(out).all():
            raise ValueError("non-finite V2 ranking scores")
        return out
