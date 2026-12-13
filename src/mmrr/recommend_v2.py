"""Single-request inference and matched CPU latency measurements for V2."""
from __future__ import annotations

import logging
import random
from collections import Counter
from pickle import UnpicklingError
from time import perf_counter

import torch

from mmrr.data.loaders import load_sequences, read_interactions
from mmrr.data.schema import Sequence
from mmrr.eval.ranking import rerank_record
from mmrr.ranker import ClipFeatures, load_lightgbm, rank_features
from mmrr.ranker_v2 import InterestScorer
from mmrr.retrieval_v2 import CandidateSearch
from mmrr.score import latency_summary
from mmrr.slate import SlatePolicy
from mmrr.tower import TowerCatalog, TowerSearch

LOG = logging.getLogger(__name__)
RUNTIME_ERRORS = (ValueError, RuntimeError, OSError)
LOAD_ERRORS = (*RUNTIME_ERRORS, KeyError, TypeError, UnpicklingError, EOFError)


class RecommendationPipeline:
    def __init__(self, search, slate, *, length, interest=None, lightgbm=None, lightgbm_error=RuntimeError,
                 startup_fallbacks=()):
        self.search, self.slate = search, slate
        self.length = length
        self.interest, self.lightgbm = interest, lightgbm
        self.lightgbm_error = lightgbm_error
        self.startup_fallbacks = tuple(startup_fallbacks)

    def recommend(self, request_id, history, k, show):
        start = perf_counter()
        if not request_id or not 1 <= show <= k <= len(self.search.catalog) or len(history) > self.length:
            raise ValueError("Require a request ID, a supported history length, and 1 <= show <= K <= catalog size")
        fallbacks = list(self.startup_fallbacks)
        known = [item for item in history if item in self.search.catalog]
        if len(known) < len(history):
            fallbacks.append("unknown_history_items_ignored")
        # Retrieval accepts the offline Sequence contract. The placeholder never enters scoring or the response.
        seq = Sequence(request_id, known, 0)
        stats = Counter()
        skip_tower = not known
        if skip_tower:
            fallbacks.append("no_known_history")
        try:
            row = next(self.search.records([seq], k, stats=stats, skip_tower=skip_tower))
        except RUNTIME_ERRORS as exc:
            if self.search.tower is None or skip_tower:
                raise
            LOG.warning("Retrieval tower failed: %s", exc)
            fallbacks.append("retrieval_tower_failed")
            stats.clear()
            row = next(self.search.records([seq], k, stats=stats, skip_tower=True))
        if stats["queries_with_backfill"] and known:
            fallbacks.append("popularity_backfill")
        if len(row["candidates"]) < k:
            fallbacks.append("candidate_shortfall")
        retrieved = perf_counter()

        ranking, version = self._rank(row, k, fallbacks)
        reranked = perf_counter()
        slate = self.slate.build(ranking, show)
        end = perf_counter()
        return {"request_id": request_id, "items": slate.order[:show], "model_version": version,
                "candidate_count": len(row["candidates"]), "fallbacks": fallbacks, "slate_changes": slate.changes,
                "timing_ms": {name: (b - a) * 1000 for name, a, b in
                              (("retrieval", start, retrieved), ("ranking", retrieved, reranked),
                               ("slate", reranked, end), ("end_to_end", start, end))}}

    def _rank(self, row, budget, fallbacks):
        order = row["candidates"]
        if not row["history"]:
            return order, "train-popularity"
        if self.interest is not None and order:
            if self.interest.k == budget:
                try:
                    ranked = self.interest.score([row], self.search.behavior)[0]["reranked"]
                    return ranked, self.interest.training["model_sha256"]
                except RUNTIME_ERRORS as exc:
                    LOG.warning("Interest ranking failed: %s", exc)
                    fallbacks.append("interest_ranking_failed")
            else:
                fallbacks.append("interest_budget_mismatch")
        if self.lightgbm is not None and order:
            booster, meta, clip = self.lightgbm
            if budget <= meta["k"]:
                try:
                    predictions = booster.predict(rank_features(row, clip, self.search.behavior), num_threads=1)
                    return rerank_record(row, predictions)["reranked"], meta["model_sha256"]
                except (*RUNTIME_ERRORS, self.lightgbm_error) as exc:
                    LOG.warning("LightGBM ranking failed: %s", exc)
                    fallbacks.append("lightgbm_ranking_failed")
            else:
                fallbacks.append("lightgbm_budget_mismatch")
        return order, "rrf"


def load_pipeline(dataset, cache, config, *, checkpoint, index, interest, towers, lightgbm, threshold, window, threads,
                  retriever, tower_quota=0):
    torch.set_num_threads(threads)
    training = dict(read_interactions(dataset, "train"))
    catalog = TowerCatalog.load(dataset, cache)
    fallbacks = []
    retrieval_tower = None
    if retriever == "hybrid-two-tower":
        try:
            if checkpoint is None or index is None:
                raise ValueError("Supply both retrieval tower and index paths to enable the fourth route")
            retrieval_tower = TowerSearch(dataset, catalog, checkpoint, index)
            if (retrieval_tower.length != config["history_length"] or retrieval_tower.training.get("holdout_fold") is not None
                    or retrieval_tower.training["n_train_users"] != len(training)):
                raise ValueError("Retrieval tower must match the serving history and full training split")
        except LOAD_ERRORS as exc:
            LOG.warning("Retrieval tower unavailable: %s", exc)
            fallbacks.append("retrieval_tower_unavailable")
            retrieval_tower = None
            retriever = "v2-hybrid"

    search = CandidateSearch(catalog, training, retrieval_tower, retriever, config["retrieval"],
                             tower_quota=tower_quota if retrieval_tower else 0)
    clip = None
    if interest is not None or lightgbm is not None:
        # V2 serving can still return fused candidates when ranking artifacts fail to load.
        try:
            clip = ClipFeatures.from_cache(cache)
        except LOAD_ERRORS as exc:
            LOG.warning("Ranking CLIP features unavailable: %s", exc)
            fallbacks.append("ranking_features_unavailable")
    din = None
    if interest is not None and clip is not None:
        try:
            din = InterestScorer(dataset, cache, clip, interest, towers, catalog=catalog)
            if din.length != config["history_length"]:
                raise ValueError("Interest ranker does not use the serving history length")
        except LOAD_ERRORS as exc:
            LOG.warning("Interest ranker unavailable: %s", exc)
            fallbacks.append("interest_ranker_unavailable")
            din = None
    tree = None
    tree_error = RuntimeError
    if lightgbm is not None and clip is not None:
        try:
            from lightgbm.basic import LightGBMError

            tree_error = LightGBMError
            booster, meta = load_lightgbm(dataset, clip, lightgbm)
            tree = booster, meta, clip
        except (*LOAD_ERRORS, tree_error, ImportError) as exc:
            LOG.warning("LightGBM unavailable: %s", exc)
            fallbacks.append("lightgbm_unavailable")
    return RecommendationPipeline(search, SlatePolicy(catalog, threshold, window), length=config["history_length"],
                                  interest=din, lightgbm=tree, lightgbm_error=tree_error, startup_fallbacks=fallbacks)


def benchmark_requests(dataset, pipeline, *, k, show, users, warmup, seed):
    sequences = load_sequences(dataset, "val")
    if not 0 <= warmup < len(sequences) or not 1 <= users <= len(sequences) - warmup:
        raise ValueError("Benchmark warmup and sample must fit the validation split")
    cohort = random.Random(seed).sample(sequences, warmup + users)
    times = {name: [] for name in ("retrieval", "ranking", "slate", "end_to_end")}
    backends, fallbacks = Counter(), Counter()
    for i, row in enumerate(cohort):
        response = pipeline.recommend(row.user, row.history[-pipeline.length:], k, show)
        if i >= warmup:
            for name, value in response["timing_ms"].items():
                times[name].append(value / 1000)
            backends[response["model_version"]] += 1
            fallbacks.update(response["fallbacks"])
    return {"dataset": dataset, "split": "val", "k": k, "show": show, "users": users, "warmup": warmup,
            "seed": seed, "ranker_versions": dict(backends), "fallbacks": dict(fallbacks),
            "retrieval_routes": list(pipeline.search.names), "slate_threshold": pipeline.slate.threshold,
            "retrieval_settings": pipeline.search.settings,
            "tower_quota": pipeline.search.tower_quota,
            "retrieval_tower_sha256": pipeline.search.tower.model_hash if pipeline.search.tower else None,
            **{name: latency_summary(values) for name, values in times.items()}}
