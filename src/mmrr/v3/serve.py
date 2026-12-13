"""End-to-end ``recommend(history, k)`` with the fallback chain (design doc 9.2, 9.3).

    from mmrr.v3.serve import recommend
    slate = recommend([11, 28, 90], k=10)        # always k items; slate.fallbacks says what degraded

Request path: validate -> user model encode (once) -> six routes -> merge -> pre-rank -> ranker -> slate.

Fallback chain (every step appends a code to ``Slate.fallbacks``; ``fallback_level`` is the worst):

| failure                               | goes to                                         | code(s)                      | level |
|---------------------------------------|-------------------------------------------------|------------------------------|-------|
| user model missing / raises           | V2 three-route retrieval (Top-400)              | user_model_unavailable/failed, v2_retrieval | 2 |
| one route raises                      | other routes refill its quota proportionally    | route_failed:<name>          | 1     |
| no V3 routes configured / loadable    | V2 three-route retrieval                        | routes_unavailable, v2_retrieval | 2 |
| every route / the merge fails         | V2 three-route retrieval                        | all_routes_failed / merge_failed, v2_retrieval | 2 |
| V2 retrieval fails too                | training popularity as the pool                 | v2_retrieval_failed          | 3     |
| pre-rank missing / raises / deadline  | the merge's own order, top 200 (RRF 60 if none) | prerank_unavailable/failed, deadline:prerank | 1 |
| ranker missing / raises               | fusion: equal-weight z-scores of the user model score, V2 E2 DIN and the pre-rank score, whichever exist | ranker_unavailable/failed | 1 |
| V2 DIN missing / raises               | Top-400 LightGBM in its place in the fusion     | v2_din_unavailable/failed    | 1     |
| LightGBM missing / raises             | fusion of what is left, else pool order         | lightgbm_unavailable/failed  | 1     |
| user model scoring raises in fusion   | fusion without it                               | user_model_scores_failed     | 1     |
| ranker stage starts past the deadline | pool order, no model scoring                    | deadline:ranker              | 1     |
| slate rules missing / raise           | ranker order                                    | slate_unavailable/failed     | 1     |
| empty history (or only unknown ids)   | training popularity + 1 explore slot            | empty_history                | 3     |
| fewer than k items at the end         | popularity backfill                             | popularity_backfill          | 1     |

Components are plugged in by configuration (``configs/v3/serve.json``): a WS4 user model path, and
for WS5/WS6 a ``factory`` ("module:function") called as ``factory(spec, context)``. Route factories return
``{name: Route}`` (``Route.retrieve(state, k) -> [[(item, score), ...]]``), scorer factories return a
``Scorer`` (``score(state, pools) -> [np.ndarray]``), an optional merge factory returns
``merge(outputs, quotas, budget) -> [pool]`` with ``outputs = {route: [per-request list]}`` (design 4.3;
``recommend`` passes one request). Until those exist the matching stage takes its
fallback, so switching to the V3 modules only changes the config.
"""
from __future__ import annotations

import importlib
import json
import logging
import zlib
from dataclasses import dataclass, field
from pathlib import Path
from time import perf_counter
from typing import Any, Callable, Mapping, Sequence

import numpy as np

from mmrr.v3 import paths
from mmrr.v3.config import config_hash, load_config, validate
from mmrr.v3.slate.policy import SCHEMA as SLATE_SCHEMA, SlatePolicy, cold_tail, popularity_slate, ranker_order
from mmrr.v3.slate.types import Pool, Slate, pool_sources

LOG = logging.getLogger(__name__)
SERVE_CONFIG = paths.CONFIG_DIR / "serve.json"
SCHEMA = {
    "k": int,
    "history_len": int,
    "slate": str,
    "user_model": Any,
    "retrieval": Any,
    "prerank": Any,
    "ranker": Any,
    "v2": Any,
    "rrf_constant": int,
    "prerank_keep": int,
    "deadline_ms": float,
    "latency_budget_ms": float,
    "torch_threads": int,
}
LEVEL_3 = ("empty_history", "v2_retrieval_failed")
LEVEL_2 = ("user_model_unavailable", "user_model_failed", "routes_unavailable", "all_routes_failed", "merge_failed",
           "v2_retrieval")
LEVEL_0 = ("unknown_history_items_ignored", "history_truncated")
STAGES = ("user_model", "retrieval", "prerank", "ranker", "slate", "end_to_end")


def fallback_level(codes: Sequence[str]) -> int:
    level = 0
    for code in codes:
        base = code.split(":")[0]
        if code in LEVEL_3:
            level = max(level, 3)
        elif code in LEVEL_2:
            level = max(level, 2)
        elif code not in LEVEL_0 and base not in LEVEL_0:
            level = max(level, 1)
    return level


def resolve(spec: str | None) -> Path | None:
    """``shared:``, ``output:``, ``data:`` prefixes or a repo-relative path. Absolute paths are refused."""
    if spec is None:
        return None
    prefix, sep, rest = spec.partition(":")
    if sep and prefix in ("shared", "output", "data"):
        if prefix == "shared":
            root = paths.shared_root()
            if root is None:
                raise FileNotFoundError("No shared store: set MMRR_SHARED_ROOT")
        else:
            root = paths.OUTPUT_ROOT if prefix == "output" else paths.DATA_ROOT
        return root / rest
    if Path(spec).is_absolute():
        raise ValueError(f"absolute paths are not allowed in configs: {spec}")
    return paths.REPO_ROOT / spec


def set_torch_threads(threads: int) -> None:
    """Single requests are tiny: torch's default thread pool (one per core) fights the BLAS pool and took
    the end-to-end P95 from 19 ms to 148 ms on a 4-core machine. 0 leaves torch as it is."""
    if threads:
        try:
            import torch
        except ImportError:   # pragma: no cover - torch is a dependency of every model stage
            return
        torch.set_num_threads(int(threads))


def model_version(model, spec: dict) -> str:
    """Readable version: artifact name, fold and the first 12 hex of model.pt's sha256."""
    meta = getattr(model, "meta", None) or {}
    digest = meta.get("model_sha256") or (meta.get("sha256") or {}).get("model.pt") or ""
    name = str(spec.get("path") or spec.get("factory") or "user_model").split(":", 1)[-1].rstrip("/")
    name = name.rsplit("/", 1)[-1]
    fold = spec.get("fold")
    name += "/full" if fold is None else f"/fold{fold}"
    return f"{name}@{digest[:12]}" if digest else name


def artifact_version(spec: dict) -> str:
    """``<artifact name>@<model weights sha256[:12]>`` from the published MANIFEST, else the name or factory."""
    if not spec.get("path"):
        return str(spec.get("factory"))
    name = str(spec["path"]).split(":", 1)[-1].rstrip("/").rsplit("/", 1)[-1]
    try:
        files = json.loads((resolve(spec["path"]) / "MANIFEST.json").read_text(encoding="utf-8"))["files"]
        digest = next((files[n] for n in ("model.pt", "model_full.pt") if n in files), "")
    except Exception:  # noqa: BLE001 - unpublished or local artifact: name only
        digest = ""
    return f"{name}@{digest[:12]}" if digest else name


def load_factory(target: str) -> Callable:
    module, _, name = target.partition(":")
    return getattr(importlib.import_module(module), name)


def _proportional(quotas: Mapping[str, int], alive: Sequence[str], budget: int) -> dict[str, int]:
    """Spread the failed routes' quota over the remaining routes in proportion to their own quotas."""
    base = {name: quotas[name] for name in alive}
    total = sum(base.values())
    if total <= 0:
        return {name: budget // max(len(alive), 1) for name in alive}
    scaled = {name: int(budget * q / total) for name, q in base.items()}
    for name in sorted(alive, key=lambda n: (-base[n], n))[:budget - sum(scaled.values())]:
        scaled[name] += 1
    return scaled


def quota_merge(outputs: Mapping[str, list], quotas: Mapping[str, int], budget: int, exclude=()) -> Pool:
    """Default merge (design 7.2): each route's first ``quota`` items, deduplicated in route order;
    every route's score and rank kept for every pooled item; shortfall refilled from later items."""
    excluded = set(int(i) for i in exclude)
    ranked = {name: [(int(i), float(s)) for i, s in out if int(i) not in excluded] for name, out in outputs.items()}
    chosen, seen = [], set()
    for name, out in ranked.items():
        for item, _ in out[:quotas.get(name, 0)]:
            if item not in seen:
                seen.add(item)
                chosen.append(item)
    for name in ranked:                       # refill in route order (seq first when configured first)
        for item, _ in ranked[name]:
            if len(chosen) >= budget:
                break
            if item not in seen:
                seen.add(item)
                chosen.append(item)
    chosen = chosen[:budget]
    scores = {n: {i: s for i, s in out} for n, out in ranked.items()}
    ranks = {n: {i: r for r, (i, _) in enumerate(out, 1)} for n, out in ranked.items()}
    pool = Pool(chosen, {n: [scores[n].get(i) for i in chosen] for n in ranked},
                {n: [ranks[n].get(i) for i in chosen] for n in ranked}, version="v3-quota-merge")
    pool.scores = rrf_scores(pool, 60).tolist()
    return pool


def zscore(values) -> np.ndarray:
    values = np.asarray(values, dtype=np.float64)
    spread = values.std()
    return (values - values.mean()) / (spread if spread > 0 else 1.0)


def fuse(parts: Mapping[str, np.ndarray]) -> np.ndarray:
    """Ranker fallback: equal-weight sum of per-request z-scores (no tuned weights)."""
    return np.sum([zscore(values) for values in parts.values()], axis=0)


def rrf_scores(pool, constant: int) -> np.ndarray:
    ranks = getattr(pool, "route_ranks", None) or {}
    out = np.zeros(len(pool.items), dtype=np.float64)
    for values in ranks.values():
        out += np.array([1.0 / (constant + r) if r is not None else 0.0 for r in values])
    return out


def subset(pool, indices: Sequence[int]):
    if hasattr(pool, "subset"):
        return pool.subset(list(indices))
    base = Pool(list(pool.items), dict(getattr(pool, "route_scores", None) or {}),
                dict(getattr(pool, "route_ranks", None) or {}), sources=pool_sources(pool))
    return base.subset(list(indices))


@dataclass
class ServeContext:
    config: dict
    items: Any = None              # SlateItems
    user_model: Any = None
    v2: Any = None
    extra: dict = field(default_factory=dict)


@dataclass
class Components:
    """Everything ``Recommender`` needs; any part may be None (its stage then falls back)."""
    catalog: frozenset
    popularity: list[int]
    slate: SlatePolicy | None = None
    user_model: Any = None
    routes: dict | None = None
    quotas: dict | None = None
    budget: int = 650
    merge: Callable | None = None
    prerank: Any = None
    ranker: Any = None
    v2: Any = None                 # V2Backend-like: retrieve, score_din, score_lightgbm, din, lightgbm
    items: Any = None              # SlateItems (popularity explore slot)
    versions: dict = field(default_factory=dict)
    startup_fallbacks: list[str] = field(default_factory=list)


class Recommender:
    def __init__(self, components: Components, cfg: Mapping, clock: Callable[[], float] = perf_counter):
        self.c = components
        self.cfg = dict(cfg)
        self.clock = clock
        self.cold = None
        if components.items is not None and components.slate is not None:
            self.cold = cold_tail(components.items, components.popularity,
                                  components.slate.cfg["explore"]["fallback_max_train_freq"])

    # ---------------------------------------------------------------- loading
    @classmethod
    def from_config(cls, cfg: Mapping | Path | str | None = None, *, warmup: int = 2, **overrides) -> "Recommender":
        if cfg is None or isinstance(cfg, (str, Path)):
            cfg = load_config(Path(cfg) if cfg else SERVE_CONFIG, SCHEMA)
        cfg = validate({**dict(cfg), **overrides}, SCHEMA, "serve")
        set_torch_threads(cfg["torch_threads"])
        startup, versions = [], {}
        items = slate = None
        slate_cfg = load_config(resolve(cfg["slate"]), SLATE_SCHEMA)
        try:
            from mmrr.v3.slate.items import SlateItems

            items = SlateItems.published(vectors=slate_cfg["vectors"], semantic_ids=slate_cfg["semantic_ids"])
            slate = SlatePolicy(items, slate_cfg)
            versions["slate"] = slate.version
        except Exception as exc:  # noqa: BLE001 - any load failure means "no slate rules"
            LOG.warning("slate rules unavailable: %s", exc)
            startup.append("slate_unavailable")
        v2 = None
        if cfg["v2"]:
            spec = cfg["v2"]
            try:
                from mmrr.v3.slate.v2_backend import V2Backend

                v2 = V2Backend(spec["dataset"], resolve(spec["cache"]), resolve(spec["v2_config"]),
                               interest=resolve(spec.get("interest")), towers=resolve(spec.get("towers")),
                               lightgbm=resolve(spec.get("lightgbm")), k=spec.get("k", 400))
                versions.update(v2_retrieval=f"v2-hybrid-{v2.k}", v2_din=v2.din_version, lightgbm=v2.lightgbm_version)
            except Exception as exc:  # noqa: BLE001
                LOG.warning("V2 fallback tier unavailable: %s", exc)
                startup.append("v2_unavailable")
        ctx = ServeContext(dict(cfg), items=items, v2=v2)
        user_model = None
        if cfg["user_model"]:
            spec = cfg["user_model"]
            try:
                if spec.get("factory"):
                    user_model = load_factory(spec["factory"])(spec, ctx)
                else:
                    from mmrr.v3.user_model.api import UserModel

                    user_model = UserModel.load(resolve(spec["path"]), spec.get("fold"))
                ctx.user_model = user_model
                versions["user_model"] = model_version(user_model, spec)
            except Exception as exc:  # noqa: BLE001
                LOG.warning("user model unavailable: %s", exc)
        routes = quotas = merge = None
        budget = 650
        if cfg["retrieval"]:
            spec = cfg["retrieval"]
            try:
                routes = load_factory(spec["factory"])(spec, ctx)
                rcfg = load_config(resolve(spec["config"])) if spec.get("config") else {}
                quotas = dict(spec.get("quotas") or rcfg.get("quotas") or {})
                budget = int(spec.get("budget") or rcfg.get("budget") or sum(quotas.values()))
                merge = load_factory(spec["merge"])(spec, ctx) if spec.get("merge") else None
                versions["retrieval"] = f"v3-routes:{config_hash({'spec': spec, 'quotas': quotas})[:12]}"
            except Exception as exc:  # noqa: BLE001
                LOG.warning("V3 routes unavailable: %s", exc)
                routes = None
        scorers = {}
        for stage in ("prerank", "ranker"):
            spec = cfg[stage]
            scorers[stage] = None
            if spec:
                try:
                    scorers[stage] = load_factory(spec["factory"])(spec, ctx)
                    versions[stage] = str(spec.get("version") or artifact_version(spec))
                except Exception as exc:  # noqa: BLE001
                    LOG.warning("%s unavailable: %s", stage, exc)
        if items is not None:
            catalog, popularity = items.catalog, items.popularity()
        elif v2 is not None:
            catalog, popularity = v2.catalog, list(v2.popularity)
        else:
            raise RuntimeError("serving needs WS3 item artifacts or the V2 tier for the catalog")
        components = Components(catalog=catalog, popularity=popularity, slate=slate, user_model=user_model,
                                routes=routes, quotas=quotas, budget=budget, merge=merge,
                                prerank=scorers["prerank"], ranker=scorers["ranker"], v2=v2, items=items,
                                versions=versions, startup_fallbacks=startup)
        recommender = cls(components, cfg)
        recommender.warmup(warmup)
        return recommender

    def warmup(self, requests: int = 2) -> None:
        """A few throwaway requests at startup: the first call pays one-off costs (lazy loads, kernel setup)
        that would otherwise push the first real request past the deadline."""
        history = [int(i) for i in list(self.c.popularity)[:5]]
        for _ in range(requests if history else 0):
            try:
                self.recommend(history, self.cfg["k"], request_id="warmup")
            except Exception as exc:  # noqa: BLE001 - warm-up must never stop startup
                LOG.warning("warm-up request failed: %s", exc)
                return

    # ---------------------------------------------------------------- request
    def recommend(self, history: Sequence[int], k: int | None = None, request_id: str = "") -> Slate:
        c = self.c
        p = self.prepare(history, k, request_id)
        if p.empty:
            explore = c.slate.cfg["explore"] if c.slate is not None else None
            if c.items is not None:
                slate = popularity_slate(c.items, c.popularity, p.k, exclude=p.history, explore=explore,
                                         request_key=request_id, cold=self.cold)
            else:
                head = [i for i in c.popularity if i not in set(p.history)][:p.k]
                slate = Slate(head, [0.0] * len(head), [["popularity"]] * len(head), ["popularity"] * len(head),
                              list(range(1, len(head) + 1)), list(head))
            return self._finish(slate, p.k, p.history, p.fallbacks, p.versions, p.start, p.marks)

        # 5. slate rules -> ranker order
        slate = None
        if c.slate is None:
            p.fallbacks.append("slate_unavailable")
        else:
            try:
                slate = c.slate.arrange(p.pool, p.scores, p.k)
            except Exception as exc:  # noqa: BLE001
                LOG.warning("slate rules failed: %s", exc)
                p.fallbacks.append("slate_failed")
        if slate is None:
            slate = plain_slate(p.pool, p.scores, p.k)
            p.versions["slate"] = "ranker_order"
        p.marks["slate"] = self.clock()
        return self._finish(slate, p.k, p.known, p.fallbacks, p.versions, p.start, p.marks)

    def prepare(self, history: Sequence[int], k: int | None = None, request_id: str = "") -> "Prepared":
        """Every stage before the slate rules: the ranked pool ``v3-slate --serve`` arranges in batch."""
        c, cfg = self.c, self.cfg
        start = self.clock()
        marks = {}
        k = int(cfg["k"] if k is None else k)
        if not isinstance(history, (list, tuple)) or any(isinstance(i, bool) or not isinstance(i, (int, np.integer))
                                                       for i in history):
            raise ValueError("history must be a list of integer item ids, oldest first")
        if not 1 <= k <= len(c.catalog):
            raise ValueError(f"k must lie in 1..{len(c.catalog)}")
        fallbacks: list[str] = []
        history = [int(i) for i in history]
        if len(history) > cfg["history_len"]:
            history = history[-cfg["history_len"]:]
            fallbacks.append("history_truncated")
        known = [i for i in history if i in c.catalog]
        if len(known) < len(history):
            fallbacks.append("unknown_history_items_ignored")
        versions = {"slate": c.versions.get("slate", "ranker_order")}
        if not known:
            fallbacks.append("empty_history")
            versions.update(retrieval="popularity", ranker="popularity")
            excluded = set(history)
            pool = Pool([i for i in c.popularity if i not in excluded][:max(k, 50)], version="popularity")
            marks["retrieval"] = self.clock()
            return Prepared(pool, -np.arange(len(pool.items), dtype=np.float64), known, history, k, fallbacks,
                            versions, marks, start, empty=True)

        # 1. user model, encoded once per request
        state = None
        if c.user_model is None:
            fallbacks.append("user_model_unavailable")
        else:
            try:
                state = c.user_model.encode([known])
                versions["user_model"] = c.versions.get("user_model")
            except Exception as exc:  # noqa: BLE001
                LOG.warning("user model failed: %s", exc)
                fallbacks.append("user_model_failed")
        marks["user_model"] = self.clock()

        # 2. retrieval and merge
        pool, v3_pool = None, False
        if state is not None:
            pool = self._v3_retrieve(state, known, fallbacks)
            v3_pool = pool is not None
            if v3_pool:
                versions["retrieval"] = c.versions.get("retrieval")
        if pool is None:
            fallbacks.append("v2_retrieval")
            try:
                if c.v2 is None:
                    raise RuntimeError("V2 tier not loaded")
                pool = c.v2.retrieve(known)
                versions["retrieval"] = c.versions.get("v2_retrieval", "v2-hybrid-400")
            except Exception as exc:  # noqa: BLE001
                LOG.warning("V2 retrieval failed: %s", exc)
                fallbacks.append("v2_retrieval_failed")
                excluded = set(known)
                pool = Pool([i for i in c.popularity if i not in excluded][:max(k, 50)], version="popularity")
                pool.scores = list(-np.arange(len(pool.items), dtype=float))
                versions["retrieval"] = "popularity"
        marks["retrieval"] = self.clock()

        # 3. pre-rank (V3 pools only; the V2 Top-400 pool goes to DIN whole, as in frozen V2)
        prerank_scores, retrieved_items = None, pool.items
        if v3_pool:
            pool, prerank_scores = self._prerank(state, pool, fallbacks, versions, start)
        marks["prerank"] = self.clock()

        # 4. ranker -> fusion of user model, V2 DIN (or LightGBM) and pre-rank scores -> pool order
        scores = self._rank(state, known, pool, prerank_scores, fallbacks, versions, start)
        marks["ranker"] = self.clock()
        return Prepared(pool, scores, known, history, k, fallbacks, versions, marks, start,
                        retrieved_items=retrieved_items)

    def _v3_retrieve(self, state, known, fallbacks):
        c = self.c
        if not c.routes or not c.quotas:
            fallbacks.append("routes_unavailable")
            return None
        outputs, failed = {}, []
        for name, route in c.routes.items():
            try:
                outputs[name] = list(route.retrieve(state, c.quotas.get(name, 0))[0])
            except Exception as exc:  # noqa: BLE001
                LOG.warning("route %s failed: %s", name, exc)
                fallbacks.append(f"route_failed:{name}")
                failed.append(name)
        if not outputs:
            fallbacks.append("all_routes_failed")
            return None
        quotas = {n: c.quotas.get(n, 0) for n in outputs}
        if failed:
            quotas = _proportional(c.quotas, list(outputs), c.budget)
            for name, quota in quotas.items():
                if quota > len(outputs[name]):
                    try:
                        outputs[name] = list(c.routes[name].retrieve(state, quota)[0])
                    except Exception:  # noqa: BLE001 - keep the first answer
                        pass
        try:
            if c.merge is not None:   # design 4.3: route -> per-request lists, one pool per request
                return c.merge({name: [out] for name, out in outputs.items()}, quotas, c.budget)[0]
            return quota_merge(outputs, quotas, c.budget, exclude=known)
        except Exception as exc:  # noqa: BLE001
            LOG.warning("merge failed: %s", exc)
            fallbacks.append("merge_failed")
            return None

    def _over(self, start) -> bool:
        return (self.clock() - start) * 1000.0 > self.cfg["deadline_ms"]

    def _prerank(self, state, pool, fallbacks, versions, start):
        c, keep = self.c, self.cfg["prerank_keep"]
        scores = None
        if c.prerank is None:
            fallbacks.append("prerank_unavailable")
        elif self._over(start):
            fallbacks.append("deadline:prerank")
        else:
            try:
                scores = np.asarray(c.prerank.score(state, [pool])[0], dtype=np.float64)
                if len(scores) != len(pool.items) or not np.isfinite(scores).all():
                    raise ValueError("pre-rank scores misaligned or non-finite")
                versions["prerank"] = c.versions.get("prerank")
            except Exception as exc:  # noqa: BLE001
                LOG.warning("pre-rank failed: %s", exc)
                fallbacks.append("prerank_failed")
                scores = None
        model_scores = scores
        if scores is None:
            own = getattr(pool, "scores", None)
            if own is not None and len(own) == len(pool.items) and np.isfinite(np.asarray(own, float)).all():
                scores = np.asarray(own, dtype=np.float64)   # WS5's merge: seq-weighted RRF
                versions["prerank"] = "merge_order"
            else:
                scores = rrf_scores(pool, self.cfg["rrf_constant"])
                versions["prerank"] = f"rrf{self.cfg['rrf_constant']}"
        order = ranker_order(np.asarray(pool.items, dtype=np.int64), scores)[:keep]
        kept = subset(pool, order)
        try:
            kept.scores = [float(scores[i]) for i in order]
        except AttributeError:
            pass
        return kept, (None if model_scores is None else model_scores[order])

    def _rank(self, state, known, pool, prerank_scores, fallbacks, versions, start) -> np.ndarray:
        c = self.c

        def checked(values):
            values = np.asarray(values, dtype=np.float64)
            if len(values) != len(pool.items) or not np.isfinite(values).all():
                raise ValueError("scores misaligned or non-finite")
            return values

        if self._over(start):                   # past the deadline: no model scoring at all
            fallbacks.append("deadline:ranker")
            versions["ranker"] = "pool_order"
            return self._pool_order(pool)
        if c.ranker is None or state is None:
            fallbacks.append("ranker_unavailable")
        else:
            try:
                scores = checked(c.ranker.score(state, [pool])[0])
                versions["ranker"] = c.versions.get("ranker")
                return scores
            except Exception as exc:  # noqa: BLE001
                LOG.warning("ranker failed: %s", exc)
                fallbacks.append("ranker_failed")
        parts = {}
        if state is not None and getattr(c.user_model, "score_all", None) is not None:
            try:
                parts["user_model"] = checked(self._user_model_scores(state, pool))
            except Exception as exc:  # noqa: BLE001
                LOG.warning("user model scoring failed: %s", exc)
                fallbacks.append("user_model_scores_failed")
        for name, attr, scorer in (("v2_din", "din", "score_din"), ("lightgbm", "lightgbm", "score_lightgbm")):
            if self._over(start):
                fallbacks.append("deadline:ranker")
                break
            if c.v2 is None or getattr(c.v2, attr, None) is None:
                fallbacks.append(f"{name}_unavailable")
                continue
            try:
                parts[name] = checked(getattr(c.v2, scorer)(known, pool))
                break
            except Exception as exc:  # noqa: BLE001
                LOG.warning("%s failed: %s", name, exc)
                fallbacks.append(f"{name}_failed")
        if prerank_scores is not None:
            parts["prerank"] = checked(prerank_scores)
        if not parts:
            versions["ranker"] = "pool_order"
            return self._pool_order(pool)
        if len(parts) == 1:
            name, scores = next(iter(parts.items()))
            versions["ranker"] = c.versions.get(name, name)
            return scores
        versions["ranker"] = "fusion:" + "+".join(parts)
        for name in parts.keys() & {"v2_din", "lightgbm"}:
            versions[name] = c.versions.get(name, name)
        return fuse(parts)

    def _user_model_scores(self, state, pool) -> np.ndarray:
        """The user model's dot-product score for each pool item (design 4.3 ``score_all``)."""
        um = self.c.user_model
        row = np.asarray(um.score_all(state)[0], dtype=np.float64)
        ids = np.asarray(um.item_ids, dtype=np.int64)
        items = np.asarray(pool.items, dtype=np.int64)
        pos = np.clip(np.searchsorted(ids, items), 0, len(ids) - 1)
        values = np.where(ids[pos] == items, row[pos], np.nan)
        finite = np.isfinite(values)
        if not finite.any():
            raise ValueError("no pool item has a user model score")
        return np.where(finite, values, values[finite].min())

    @staticmethod
    def _pool_order(pool) -> np.ndarray:
        if getattr(pool, "scores", None) is not None and len(pool.scores) == len(pool.items):
            return np.asarray(pool.scores, dtype=np.float64)
        return -np.arange(len(pool.items), dtype=np.float64)

    def _finish(self, slate: Slate, k, history, fallbacks, versions, start, marks) -> Slate:
        c = self.c
        if len(slate.items) < k:
            taken = set(slate.items) | set(history)
            extra = [i for i in c.popularity if i not in taken][:k - len(slate.items)]
            if extra:
                fallbacks.append("popularity_backfill")
            slate.items += extra
            slate.scores += [0.0] * len(extra)
            slate.sources += [["popularity"] for _ in extra]
            slate.reasons += ["popularity"] * len(extra)
            slate.ranker_ranks += [None] * len(extra)
            slate.order = slate.items + [i for i in slate.order if i not in set(slate.items)]
        end = self.clock()
        slate.fallbacks = list(c.startup_fallbacks) + fallbacks
        slate.fallback_level = fallback_level(fallbacks)
        slate.model_versions = {**{key: value for key, value in versions.items() if value is not None}}
        previous, timing = start, {}
        for stage in STAGES[:-1]:
            if stage in marks:
                timing[stage] = (marks[stage] - previous) * 1000.0
                previous = marks[stage]
        timing["end_to_end"] = (end - start) * 1000.0
        slate.timing_ms = timing
        return slate


@dataclass
class Prepared:
    """One request after the ranker: the pool, its scores and what degraded so far."""
    pool: Any
    scores: np.ndarray
    known: list
    history: list
    k: int
    fallbacks: list
    versions: dict
    marks: dict
    start: float
    empty: bool = False
    retrieved_items: Any = None      # the pool before pre-rank (for recall bookkeeping)

    @property
    def fallback_level(self) -> int:
        return fallback_level(self.fallbacks)


def plain_slate(pool, scores, k) -> Slate:
    items = np.asarray(pool.items, dtype=np.int64)
    order = ranker_order(items, np.asarray(scores, dtype=np.float64))
    head = order[:k]
    return Slate([int(items[i]) for i in head], [float(scores[i]) for i in head], pool_sources(pool, head),
                 ["rank"] * len(head), list(range(1, len(head) + 1)), [int(items[i]) for i in order])


_CACHE: dict = {}


def recommend(history: list[int], k: int = 10, config: Mapping | Path | str | None = None,
              request_id: str = "") -> Slate:
    """Design 4.3 entry point. The recommender for a config is built once per process."""
    key = config_hash(dict(config)) if isinstance(config, Mapping) else str(config or SERVE_CONFIG)
    if key not in _CACHE:
        _CACHE[key] = Recommender.from_config(config)
    return _CACHE[key].recommend(history, k, request_id=request_id)


def request_key(history: Sequence[int]) -> str:
    return f"{zlib.crc32(' '.join(map(str, history)).encode()):08x}"
