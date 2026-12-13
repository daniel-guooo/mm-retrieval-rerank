"""Train-only co-visitation and ordered transition retrieval."""
from __future__ import annotations

import math
from collections import Counter, defaultdict
from itertools import chain, islice

from mmrr.eval.ranking import candidate_record
from mmrr.multiroute import reciprocal_rank_scores

ROUTE_WEIGHTS = {"clip": 1, "covisit": 1, "transition": 2}
RRF_CONSTANT = 60
TRANSITION_WINDOW = 3
HISTORY_DECAY = 0.8


class BehaviorIndex:
    def __init__(self, sequences, catalog):
        frequency = Counter()
        covisit = defaultdict(Counter)
        transition = defaultdict(Counter)
        for items in sequences:
            distinct = set(items)
            if not distinct <= catalog:
                raise ValueError("A behavior training item is missing from the catalog")
            frequency.update(distinct)
            for source in distinct:
                covisit[source].update(distinct - {source})
            for position, source in enumerate(items):
                following = items[position + 1:position + 1 + TRANSITION_WINDOW]
                for distance, candidate in enumerate(following, 1):
                    if source != candidate:
                        transition[source][candidate] += 1 / distance

        self.edges = {"covisit": covisit, "transition": transition}
        self.frequency = frequency
        self.normalizers = {item: math.sqrt(count) for item, count in frequency.items()}
        self.fallback = sorted(catalog, key=lambda item: (-frequency[item], item))

    def retrieve(self, history, route, k):
        neighbors = self.edges[route]
        scores = Counter()
        for age, source in enumerate(reversed(history)):
            if source not in self.normalizers:
                continue
            recency = HISTORY_DECAY ** age / self.normalizers[source]
            for candidate, count in neighbors.get(source, {}).items():
                scores[candidate] += count * recency / self.normalizers[candidate]
        history_items = set(history)
        ranked = sorted(scores.keys() - history_items, key=lambda item: (-scores[item], item))[:k]
        return {item: scores[item] for item in ranked}


def behavior_candidate_record(sequence, index, retriever, k, clip=None, *, sasrec=None, route_hits=None):
    if retriever == "hybrid":
        routes = {
            "clip": clip,
            "covisit": index.retrieve(sequence.history, "covisit", k),
            "transition": index.retrieve(sequence.history, "transition", k),
        }
        weights = ROUTE_WEIGHTS
        if sasrec is not None:
            routes["sasrec"] = sasrec
            weights = {**weights, "sasrec": 1}
        scores = reciprocal_rank_scores(routes.values(), [weights[name] for name in routes], RRF_CONSTANT)
        candidates = sorted(scores, key=lambda item: (-scores[item], item))[:k]
    elif retriever in ("covisit", "transition"):
        scores = index.retrieve(sequence.history, retriever, k)
        routes = {retriever: scores}
        excluded = set(sequence.history) | set(scores)
        backfill = (item for item in index.fallback if item not in excluded)
        candidates = list(islice(chain(scores, backfill), k))
    else:
        raise ValueError(f"Unknown behavior retriever: {retriever}")

    if route_hits is not None:
        for name, route in routes.items():
            route_hits[name] += sequence.target in route
    if len(candidates) != k:
        raise ValueError(f"Fewer than {k} eligible candidates for {sequence.user}")
    record = candidate_record(sequence, candidates, [scores.get(item, 0.0) for item in candidates])
    ranks = {name: {item: rank for rank, item in enumerate(route, 1)} for name, route in routes.items()}
    record["route_ranks"] = {name: [route.get(item) for item in candidates] for name, route in ranks.items()}
    record["route_scores"] = {name: [route.get(item) for item in candidates] for name, route in routes.items()}
    return record
