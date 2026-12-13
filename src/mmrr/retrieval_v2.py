"""V2 exact candidate routes and portable validation/test manifests."""
from __future__ import annotations

import random
from collections import Counter
from dataclasses import replace
from itertools import islice, repeat
from time import perf_counter

import numpy as np
import torch

from mmrr.artifacts import atomic_path, require_new, save_json, save_jsonl, sha256
from mmrr.behavior import HISTORY_DECAY, TRANSITION_WINDOW, BehaviorIndex
from mmrr.data.loaders import dataset_dir, read_interactions
from mmrr.data.schema import Sequence
from mmrr.eval.ranking import candidate_record
from mmrr.interest import history_similarities, interest_scores
from mmrr.multiroute import TOWER_ROUTES, V2_METHODS, reciprocal_rank_scores
from mmrr.retrieval import item_vectors
from mmrr.tower import TowerCatalog, TowerSearch


def validate_tower_quota(tower_quota, k):
    if type(tower_quota) is not int or not 0 <= tower_quota < k:
        raise ValueError("Tower quota must be nonnegative and below the total candidate budget")


def merge_routes(history, routes, catalog, fallback, k, weights, constant, *, tower_quota=0):
    validate_tower_quota(tower_quota, k)
    excluded = set(history)
    routes = {name: {item: score for item, score in route.items() if item in catalog and item not in excluded}
              for name, route in routes.items()}
    scores = reciprocal_rank_scores(routes.values(), [weights[name] for name in routes], constant)

    def ordered(items, ranking):
        return sorted(items, key=lambda item: (-ranking.get(item, 0.0), item))

    if tower_quota and routes.get("two_tower"):
        # Reserve places for items absent from the complete three-route Top-K.
        base_routes = {name: route for name, route in routes.items() if name != "two_tower"}
        base_scores = reciprocal_rank_scores(base_routes.values(), [weights[name] for name in base_routes], constant)
        base = ordered(base_scores, base_scores)[:k]
        base_excluded = set(base) | excluded
        base.extend(islice((item for item in fallback if item in catalog and item not in base_excluded), k - len(base)))
        base_ids = set(base)
        added = list(islice((item for item in routes["two_tower"] if item not in base_ids), tower_quota))
        candidates = ordered(base[:k - len(added)] + added, scores)
    else:
        candidates = ordered(scores, scores)[:k]
    selected = set(candidates) | excluded
    fill = list(islice((item for item in fallback if item in catalog and item not in selected), k - len(candidates)))
    ranks = {name: {item: rank for rank, item in enumerate(route, 1)} for name, route in routes.items()}
    return (candidates + fill, [scores.get(item, 0.0) for item in candidates] + [0.0] * len(fill), routes, ranks,
            [item for item in candidates if item not in scores] + fill)


class CandidateSearch:
    def __init__(self, catalog, training, tower, method, settings, *, tower_quota=0):
        self.names = V2_METHODS[method]
        self.ids = catalog.ids
        self.catalog = frozenset(self.ids.tolist())
        self.lookup = {item: row for row, item in enumerate(self.ids.tolist())}
        self.present = catalog.mask.any(axis=1)
        self.vectors = (item_vectors(catalog.text * catalog.mask[:, :1], catalog.cover * catalog.mask[:, 1:],
                                     "fusion") if "clip" in self.names else None)
        self.behavior = BehaviorIndex(training.values(), self.catalog)
        self.fallback = [item for item in self.behavior.fallback if self.behavior.frequency[item]]
        self.tower = tower
        self.settings = settings
        self.tower_quota = tower_quota

    def content_routes(self, sequences, k, batch_size):
        usable = [replace(seq, history=[item for item in seq.history
                                       if item in self.lookup and self.present[self.lookup[item]]])
                  for seq in sequences]
        similarities = history_similarities([seq for seq in usable if seq.history], self.ids, self.vectors,
                                            batch_size, lookup=self.lookup)
        for original, seq in zip(sequences, usable, strict=True):
            if not seq.history:
                yield {}
                continue
            _, _, matrix = next(similarities)
            scores = interest_scores(matrix, "max_last_025")
            scores[~self.present] = -np.inf
            scores[[self.lookup[item] for item in original.history if item in self.lookup]] = -np.inf
            order = np.argsort(-scores, kind="stable")[:k]
            yield {int(self.ids[row]): float(scores[row]) for row in order if np.isfinite(scores[row])}

    def records(self, sequences, k, batch_size=128, *, route_hits=None, unique_hits=None, stats=None, skip_tower=False):
        clip = (self.content_routes(sequences, k, batch_size) if "clip" in self.names
                else repeat({}, len(sequences)))
        tower = (self.tower.retrieve((seq.history for seq in sequences), k, batch_size) if self.tower and not skip_tower
                 else repeat({}, len(sequences)))
        for seq, content, vectors in zip(sequences, clip, tower, strict=True):
            routes = {"clip": content, "two_tower": vectors}
            for name in ("covisit", "transition"):
                if name in self.names:
                    routes[name] = self.behavior.retrieve(seq.history, name, k)
            candidates, scores, filtered, ranks, fill = merge_routes(
                seq.history, {name: routes[name] for name in self.names}, self.catalog, self.fallback, k,
                self.settings["weights"], self.settings["rrf_constant"], tower_quota=self.tower_quota)
            if route_hits is not None:
                hit_routes = [name for name, route in filtered.items() if seq.target in route]
                route_hits.update(hit_routes)
                if unique_hits is not None and len(hit_routes) == 1:
                    unique_hits.update(hit_routes)
            if stats is not None:
                stats["queries_with_backfill"] += bool(fill)
                stats["queries_below_budget"] += len(candidates) < k
                stats["target_in_history"] += seq.target in seq.history
            record = candidate_record(seq, candidates, scores)
            record["route_scores"] = align_routes(filtered, candidates)
            record["route_ranks"] = align_routes(ranks, candidates)
            yield record


def align_routes(routes, candidates):
    return {name: [routes[name].get(item) for item in candidates] if name in routes else [None] * len(candidates)
            for name in TOWER_ROUTES}


def export_v2_candidates(dataset, split, cache, output, config, *, method, k, batch_size, max_users,
                         checkpoint, embeddings, benchmark_users, threads, tower_quota=0):
    if split not in ("val", "test"):
        raise ValueError("V2 evaluation manifests require val/test. Training queries use prepare-prefixes.")
    needs_tower = "two_tower" in V2_METHODS[method]
    if (needs_tower and (checkpoint is None or embeddings is None)
            or not needs_tower and (checkpoint is not None or embeddings is not None)):
        raise ValueError("Tower routes require both the checkpoint and video embeddings")
    validate_tower_quota(tower_quota, k)
    if tower_quota and method != "hybrid-two-tower":
        raise ValueError("The tower-only quota requires three-route retrieval plus the tower")

    meta_path = output.with_suffix(".meta.json")
    require_new(output, meta_path)
    torch.set_num_threads(threads)
    catalog = TowerCatalog.load(dataset, cache)
    tower = TowerSearch(dataset, catalog, checkpoint, embeddings) if needs_tower else None
    if tower and tower.training.get("holdout_fold") is not None:
        raise ValueError("V2 evaluation candidates require a tower fitted on the full training split")
    length = config["history_length"]
    if tower and tower.length != length:
        raise ValueError("The V2 config and tower checkpoint use different history lengths")
    training = dict(read_interactions(dataset, "train"))
    sequences = [Sequence(user, items[-length - 1:-1], items[-1])
                 for user, items in read_interactions(dataset, split) if len(items) >= 2]
    total = len(sequences)
    sequences = sequences[:max_users]
    if not sequences or len(catalog.ids) < k:
        raise ValueError("Use a nonempty split and a budget that fits the catalog")
    if training.keys() & {seq.user for seq in sequences}:
        raise ValueError("Training users must be disjoint from evaluation users")
    search = CandidateSearch(catalog, training, tower, method, config["retrieval"], tower_quota=tower_quota)
    if not {item for seq in sequences for item in [*seq.history, seq.target]} <= search.catalog:
        raise ValueError("Evaluation IDs are missing from the frozen catalog")

    route_hits, unique_hits, stats = Counter(), Counter(), Counter()
    start = perf_counter()
    with atomic_path(meta_path) as staged_meta, atomic_path(output) as staged_rows:
        count = save_jsonl(staged_rows, search.records(sequences, k, batch_size, route_hits=route_hits,
                                                       unique_hits=unique_hits, stats=stats))
        batch_seconds = perf_counter() - start
        latency = None
        if benchmark_users:
            from mmrr.score import latency_summary

            seed = config["seed"]
            warmup = min(5, len(sequences) - 1)
            sample = random.Random(seed).sample(sequences, min(benchmark_users + warmup, len(sequences)))
            timings = []
            for seq in sample:
                start = perf_counter()
                next(search.records([seq], k))
                timings.append(perf_counter() - start)
            latency = latency_summary(timings[warmup:]) | {"n_users": len(timings) - warmup, "seed": seed,
                                                           "warmup": warmup, "torch_threads": threads}
        directory = dataset_dir(dataset)
        save_json(staged_meta, {
            "schema_version": 1, "dataset": dataset, "split": split, "method": method, "k": k,
            "n_users": count, "n_users_total": total, "n_items": len(catalog.ids),
            "n_behavior_train_users": len(training), "behavior_train_manifest_sha256": None,
            "source_sha256": {**catalog.hashes, "train.tsv": sha256(directory / "train.tsv"),
                              f"{split}.tsv": sha256(directory / f"{split}.tsv")},
            "config": config, "history_decay": HISTORY_DECAY, "transition_window": TRANSITION_WINDOW,
            "route_hits_at_k": {name: route_hits[name] for name in search.names},
            "route_unique_hits_at_k": {name: unique_hits[name] for name in search.names},
            "retrieval_cpu_latency": latency, "batch_seconds": batch_seconds, **stats,
            "tower_model_sha256": tower.model_hash if tower else None,
            "video_index_sha256": tower.index_hash if tower else None,
            **({"tower_quota": tower_quota} if tower_quota else {}),
            "manifest_sha256": sha256(staged_rows),
        }, meta=True)
    return count
