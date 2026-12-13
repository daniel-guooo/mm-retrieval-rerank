"""Retriever: builds the configured routes, runs them on a batch and merges by quota."""
from __future__ import annotations

from time import perf_counter
from typing import Mapping, Sequence

from mmrr.v3.retrieval.assets import FoldAssets
from mmrr.v3.retrieval.base import CandidatePool, RouteOutput, merge
from mmrr.v3.retrieval.batch import RetrievalBatch
from mmrr.v3.retrieval.routes.ablation import ClipRoute, TwoTowerRoute
from mmrr.v3.retrieval.routes.cf import CFRoute
from mmrr.v3.retrieval.routes.cluster import ClusterRoute
from mmrr.v3.retrieval.routes.cold import ColdRoute
from mmrr.v3.retrieval.routes.explore import ExploreRoute
from mmrr.v3.retrieval.routes.multi import MultiRoute
from mmrr.v3.retrieval.routes.seq import SeqRoute


def build_routes(cfg: Mapping) -> dict:
    cf, cl, co, ex = cfg["cf"], cfg["cluster"], cfg["cold"], cfg["explore"]
    factories = {
        "seq": lambda: SeqRoute(),
        "multi": lambda: MultiRoute(cfg["multi_per_interest"], cfg["multi_source"], cfg["multi_interests"]),
        "cf": lambda: CFRoute(cf["recent"], cf["decay"], cf["weights"], cf["depth"], cfg["rrf_constant"]),
        "cluster": lambda: ClusterRoute(cl["level"], cl["seq_window"], cl["deficit_ratio"], cl["max_clusters"]),
        "cold": lambda: ColdRoute(co["max_freq"], co["w_max"], co["w_last"], co["history"], co["sources"]),
        "explore": lambda: ExploreRoute(ex["max_freq"], ex["level"]),
        "clip": lambda: ClipRoute(),
        "two_tower": lambda: TwoTowerRoute(),
    }
    return {name: factories[name]() for name in cfg["quotas"]}


class Retriever:
    def __init__(self, assets: FoldAssets, cfg: Mapping, routes: Mapping | None = None):
        self.assets = assets
        self.cfg = cfg
        self.quotas = dict(cfg["quotas"])
        self.budget = int(cfg["budget"])
        self.routes = dict(routes) if routes is not None else build_routes(cfg)

    def depth(self, name: str) -> int:
        """seq goes deeper than its quota so the pool can be topped up to the budget."""
        return max(self.quotas[name], self.budget) if name == "seq" else self.quotas[name]

    def interest_hint(self) -> tuple[str, int] | None:
        """Lets the batch score the multi route's interest vectors together with the short vector."""
        if self.quotas.get("multi", 0) > 0 and "multi" in self.routes:
            return self.cfg["multi_source"], int(self.cfg["multi_interests"])
        return None

    def outputs(self, histories: Sequence[Sequence[int]], timings: dict | None = None,
                state=None) -> dict[str, RouteOutput]:
        start = perf_counter()
        batch = RetrievalBatch(self.assets, histories, state, self.interest_hint())
        if timings is not None:
            timings.setdefault("encode", []).append(perf_counter() - start)
        out = {}
        for name, route in self.routes.items():
            if self.quotas.get(name, 0) <= 0:
                continue
            start = perf_counter()
            out[name] = route.retrieve(batch, self.depth(name))
            if timings is not None:
                timings.setdefault(name, []).append(perf_counter() - start)
        return out

    def merge(self, outputs: Mapping[str, RouteOutput], quotas: Mapping[str, int] | None = None,
              timings: dict | None = None) -> list[CandidatePool]:
        start = perf_counter()
        pools = merge(outputs, quotas or self.quotas, self.budget, "seq", self.cfg["rrf_constant"],
                      self.cfg.get("rrf_weights"))
        if timings is not None:
            timings.setdefault("merge", []).append(perf_counter() - start)
        return pools

    def retrieve(self, histories: Sequence[Sequence[int]], timings: dict | None = None) -> list[CandidatePool]:
        return self.merge(self.outputs(histories, timings), timings=timings)
