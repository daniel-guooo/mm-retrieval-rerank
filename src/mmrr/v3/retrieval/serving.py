"""Serving adapters for WS7's ``recommend()`` (docs/v3_serving.md): ``factory(spec, context)``.

``routes`` returns ``{name: Route}`` with ``Route.retrieve(state, k)`` over a WS4 ``UserState``; the routes of
one request share a single ``RetrievalBatch`` (user scores computed once). ``seq`` always goes to the pool
budget so the merge can top up. ``merge`` returns the WS5 quota merge (``CandidatePool`` objects).

serve.json::

    "retrieval": {"factory": "mmrr.v3.retrieval.serving:routes", "merge": "mmrr.v3.retrieval.serving:merge",
                  "config": "configs/v3/retrieval.json", "budget": 650}
"""
from __future__ import annotations

from pathlib import Path

import numpy as np

from mmrr.v3 import paths
from mmrr.v3.retrieval import settings
from mmrr.v3.retrieval.assets import FoldAssets, build_graph, load_item_features, train_sequences
from mmrr.v3.retrieval.base import merge as quota_merge
from mmrr.v3.retrieval.base import merge_one
from mmrr.v3.retrieval.batch import RetrievalBatch
from mmrr.v3.retrieval.retriever import build_routes


def _config(spec: dict) -> dict:
    path = spec.get("config")
    cfg = settings.load(paths.REPO_ROOT / path if path and not Path(path).is_absolute() else path)
    if spec.get("quotas"):
        cfg = settings.check({**cfg, "quotas": dict(spec["quotas"])})
    if spec.get("budget"):
        cfg["budget"] = int(spec["budget"])
    return cfg


class _Shared:
    def __init__(self, assets: FoldAssets, budget: int, interests: tuple[str, int] | None = None):
        self.assets = assets
        self.budget = budget
        self.interests = interests
        self._state = None
        self._batch = None

    def batch(self, state) -> RetrievalBatch:
        if self._state is not state:
            self._state = state
            self._batch = RetrievalBatch(self.assets, state.histories, state, self.interests)
        return self._batch


class ServeRoute:
    def __init__(self, name: str, route, shared: _Shared):
        self.name = name
        self.route = route
        self.shared = shared

    def retrieve(self, state, k: int):
        depth = max(k, self.shared.budget) if self.name == "seq" else k
        return self.route.retrieve(self.shared.batch(state), depth)


def load_assets(cfg: dict, user_model) -> FoldAssets:
    sources = tuple(name for name, w in cfg["cold"]["sources"].items() if w)
    items = load_item_features(None, cfg["item_vectors"], cfg["semantic_ids"], with_clip="clip" in cfg["quotas"],
                               sources=sources)
    graph = build_graph(items.item_ids, train_sequences(), None, None)
    return FoldAssets(None, items, user_model, graph)


def routes(spec: dict, context) -> dict:
    if getattr(context, "user_model", None) is None:
        raise RuntimeError("WS5 routes need the WS4 user model (serve.json user_model)")
    cfg = _config(spec)
    hint = (cfg["multi_source"], int(cfg["multi_interests"])) if cfg["quotas"].get("multi", 0) > 0 else None
    shared = _Shared(load_assets(cfg, context.user_model), cfg["budget"], hint)
    return {name: ServeRoute(name, route, shared) for name, route in build_routes(cfg).items()
            if cfg["quotas"].get(name, 0) > 0 and name not in settings.ABLATION_ROUTES}


def merge(spec: dict, context):
    cfg = _config(spec)
    constant, weights = int(cfg["rrf_constant"]), dict(cfg.get("rrf_weights") or {})

    def run(outputs, quotas, budget):
        """``outputs``: route -> one request's [(item, score)] (how serve.py calls it), or route -> per-request
        lists (batched); returns a list of pools either way."""
        if _single_request(outputs):
            return [merge_one(outputs, quotas, budget, "seq", constant, weights)]
        return quota_merge(outputs, quotas, budget, "seq", constant, weights)

    return run


def _single_request(outputs) -> bool:
    first = next((v for v in outputs.values() if len(v)), None)
    if first is None:
        return True
    head = first[0]
    return isinstance(head, tuple) or (len(head) == 2 and np.isscalar(head[0]))
