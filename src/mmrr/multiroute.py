"""Candidate merging and reciprocal rank fusion."""

TOWER_ROUTES = ("clip", "covisit", "transition", "two_tower")
V2_METHODS = {
    "v2-hybrid": TOWER_ROUTES[:-1],
    "two-tower": ("two_tower",),
    "hybrid-two-tower": TOWER_ROUTES,
}


def reciprocal_rank_scores(routes, weights, constant=60):
    scores = {}
    for route, weight in zip(routes, weights, strict=True):
        ranks = {item: rank for rank, item in enumerate(route, 1)}
        for item, rank in ranks.items():
            scores[item] = scores.get(item, 0.0) + weight / (constant + rank)
    return scores


def quota_union(routes, quotas):
    if len(routes) != len(quotas) or any(q < 0 for q in quotas):
        raise ValueError('Invalid route quotas')
    chosen, seen, sources = [], set(), []
    for route_index, (route, quota) in enumerate(zip(routes, quotas)):
        added = 0
        for item in route:
            if added == quota:
                break
            if item not in seen:
                chosen.append(item)
                seen.add(item)
                sources.append(route_index)
                added += 1
        if added != quota:
            raise ValueError('Route depth insufficient to fill unique quota')
    # Ordering only: unweighted RRF using available route ranks; does not select candidates.
    fused = reciprocal_rank_scores(routes, [1] * len(routes))
    scores = [fused[item] for item in chosen]
    order = sorted(range(len(chosen)), key=lambda i: (-scores[i], chosen[i]))
    return [chosen[i] for i in order], [scores[i] for i in order], [sources[i] for i in order]
