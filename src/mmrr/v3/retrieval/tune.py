"""Quota tuning on validation (design doc 7.2): at most three levels per route, coordinate search.

Route outputs are computed once at each route's deepest level; every quota setting is then an exact
re-merge. Objective before WS6 ships: pre-rank Recall@200 of the merged pool (a fixed pre-ranker scores
every setting); pool recall is reported alongside.
"""
from __future__ import annotations

import itertools
from typing import Mapping, Sequence

import numpy as np

from mmrr.v3.prerank.data import PoolArrays, encode_short, positions_of
from mmrr.v3.retrieval.base import merge


def pools_to_arrays(pools, targets, routes: Sequence[str], short: np.ndarray, backend, train_freq) -> PoolArrays:
    width = max(len(p) for p in pools)
    n = len(pools)
    ids = np.full((n, width), -1, dtype=np.int64)
    ranks = np.zeros((n, len(routes), width), dtype=np.int16)
    target_index = np.full(n, -1, dtype=np.int64)
    for i, (pool, target) in enumerate(zip(pools, targets)):
        m = len(pool)
        ids[i, :m] = pool.item_array
        for j, route in enumerate(routes):
            if route in pool.route_names:
                ranks[i, j, :m] = np.minimum(pool.rank_matrix[pool.route_names.index(route)], 32767)
        rank = pool.rank_of(target)
        if rank is not None:
            target_index[i] = rank - 1
    catalog = np.asarray(backend.item_ids)
    return PoolArrays(np.arange(n).astype(str), np.asarray(targets, dtype=np.int64),
                      positions_of(ids, catalog).astype(np.int32), ids.astype(np.int32), ranks, target_index,
                      short, None, np.asarray(backend.item_embeddings(), dtype=np.float32),
                      np.log1p(np.asarray(train_freq, dtype=np.float32)), list(routes))


def evaluate_setting(outputs, quotas: Mapping[str, int], budget: int, targets, routes, short, backend, freq,
                     model=None, constant: int = 60, weights: Mapping[str, float] | None = None) -> dict:
    from mmrr.v3.prerank.train import recall_at, score_arrays

    pools = merge({k: v for k, v in outputs.items() if quotas.get(k, 0) > 0}, quotas, budget, "seq", constant, weights)
    hit = np.array([p.rank_of(t) is not None for p, t in zip(pools, targets)])
    seq_rank = [next((r for r, (i, _) in enumerate(seq, 1) if i == t), None) for seq, t in zip(outputs["seq"], targets)]
    matched = np.array([r is not None and r <= len(p) for r, p in zip(seq_rank, pools)])
    result = {"pool_recall": float(hit.mean()), "mean_pool_size": float(np.mean([len(p) for p in pools])),
              "seq_recall_matched": float(matched.mean()), "gain_over_seq": float(hit.mean() - matched.mean())}
    target_pos = positions_of(np.asarray(targets, dtype=np.int64)[:, None], np.asarray(backend.item_ids))[:, 0]
    target_freq = np.where(target_pos >= 0, np.asarray(freq)[np.maximum(target_pos, 0)], 0)
    low = (target_freq >= 1) & (target_freq <= 10)
    if low.any():
        result["lowfreq_pool_recall"] = float(hit[low].mean())
        result["lowfreq_seq_recall_matched"] = float(matched[low].mean())
    if model is not None:
        data = pools_to_arrays(pools, targets, routes, short, backend, freq)
        result.update({f"prerank_recall{k}": v for k, v in
                       recall_at(score_arrays(model, data), data.target_index, (10, 100, 200)).items()})
    return result


def coordinate_search(outputs, grid: Mapping[str, Sequence[int]], start: Mapping[str, int], budget: int, targets,
                      routes, short, backend, freq, model=None, objective: str = "prerank_recall@200",
                      rounds: int = 2, log=print) -> tuple[dict, list[dict]]:
    current = dict(start)
    trials: list[dict] = []
    cache: dict = {}

    def run(quotas):
        key = tuple(sorted(quotas.items()))
        if key not in cache:
            cache[key] = evaluate_setting(outputs, quotas, budget, targets, routes, short, backend, freq, model)
            trials.append({"quotas": dict(quotas), **cache[key]})
            log(f"{dict(quotas)} -> {cache[key]}")
        return cache[key][objective]

    best = run(current)
    for _ in range(rounds):
        improved = False
        for route, levels in grid.items():
            for level in levels:
                if level == current[route]:
                    continue
                trial = {**current, route: level}
                value = run(trial)
                if value > best + 1e-9:
                    best, current, improved = value, trial, True
        if not improved:
            break
    return current, trials
