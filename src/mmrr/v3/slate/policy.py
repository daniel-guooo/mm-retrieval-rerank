"""Slate policy (design doc 9.1): rules run in order over the ranker's top window, each switchable.

1. MMR: greedy over the top ``window`` (50) by ranker score; step score =
   lambda * relevance - (1 - lambda) * max cosine to the items already chosen (WS3 aligned vectors),
   relevance = min-max normalised ranker score inside the window.
2. Dispersal: adjacent items share neither the first-level semantic id nor the primary hashtag, and
   one first-level cluster fills at most ``max_per_cluster`` of the top ``cap_window`` places.
   When no remaining item satisfies everything, the cap is kept and adjacency relaxed; when even the
   cap cannot hold, the next item in MMR order is taken (the slate is always filled).
3. Explore slot: position ``position`` (8) goes to the highest-scoring candidate of the window that
   came from the explore or cold route (WS5). Pools without those routes (the V2 stand-in) use the
   cold-route definition: train frequency <= ``fallback_max_train_freq``. It is skipped when such an
   item is already in the slate, or when its relevance (min-max inside the window, as for MMR) is
   below ``min_ratio`` times the window's ``percentile``-th relevance. The slate layer selects from the
   ranker's top window only ("列表层在精排前 50 里选出 10 条"), so the explore item does too.
4. Reasons: every slate item records ``rank`` (the ranker's own next choice), ``mmr_swap``,
   ``dispersal_swap`` or ``explore`` (the last rule that overrode the ranker for that place).

Ties in ranker score break by item id ascending (design 4.1). Rules never add items outside the pool.
"""
from __future__ import annotations

from collections import Counter
from typing import Any, Mapping

import numpy as np

from mmrr.v3.config import config_hash, validate
from mmrr.v3.slate.items import SlateItems
from mmrr.v3.slate.types import Slate, pool_routes, pool_sources

SCHEMA = {
    "k": int,
    "window": int,
    "vectors": str,
    "semantic_ids": str,
    "mmr": {"enabled": bool, "lambda": float},
    "dispersal": {"enabled": bool, "adjacent_keys": [str], "cluster_key": str, "max_per_cluster": int,
                  "cap_window": int},
    "explore": {"enabled": bool, "position": int, "routes": [str], "fallback_max_train_freq": int,
                "percentile": float, "min_ratio": float},
    "lambda_grid": [float],
    "max_ndcg_drop": float,
    "lowfreq_max_train_freq": int,
}
ADJACENT_KEYS = ("semantic_id_level1", "primary_hashtag")


def check_config(cfg: Mapping) -> dict:
    cfg = validate(cfg, SCHEMA, "slate")
    if not 1 <= cfg["k"] <= cfg["window"]:
        raise ValueError("slate: need 1 <= k <= window")
    if not 0.0 <= cfg["mmr"]["lambda"] <= 1.0:
        raise ValueError("slate: mmr.lambda must lie in [0, 1]")
    if set(cfg["dispersal"]["adjacent_keys"]) - set(ADJACENT_KEYS) or cfg["dispersal"]["cluster_key"] != ADJACENT_KEYS[0]:
        raise ValueError(f"slate: dispersal keys must come from {ADJACENT_KEYS}")
    if cfg["dispersal"]["max_per_cluster"] < 1 or cfg["explore"]["position"] < 1:
        raise ValueError("slate: max_per_cluster and explore.position must be positive")
    if not 0.0 <= cfg["explore"]["percentile"] <= 100.0:
        raise ValueError("slate: explore.percentile must lie in [0, 100]")
    return cfg


def with_rules(cfg: Mapping, *, mmr: bool | None = None, dispersal: bool | None = None, explore: bool | None = None,
               mmr_lambda: float | None = None) -> dict:
    """Copy of a slate config with rules switched (ablations and the lambda sweep)."""
    out = {key: (dict(value) if isinstance(value, Mapping) else value) for key, value in cfg.items()}
    for name, flag in (("mmr", mmr), ("dispersal", dispersal), ("explore", explore)):
        if flag is not None:
            out[name]["enabled"] = flag
    if mmr_lambda is not None:
        out["mmr"]["lambda"] = float(mmr_lambda)
    return check_config(out)


def ranker_order(items: np.ndarray, scores: np.ndarray) -> np.ndarray:
    """Indices by score descending, ties by item id ascending (design 4.1)."""
    return np.lexsort((items, -scores))


def mmr_order(relevance: np.ndarray, vectors: np.ndarray, lam: float,
              steps: int | None = None) -> tuple[list[int], list[bool]]:
    """Greedy MMR over window positions (already in ranker order): the first ``steps`` picks and,
    for each, whether it overrode the ranker's next choice."""
    n = len(relevance)
    sims = vectors @ vectors.T
    remaining = np.ones(n, dtype=bool)
    max_sim = np.zeros(n, dtype=np.float64)
    order, swapped = [], []
    for step in range(n if steps is None else min(steps, n)):
        gain = lam * relevance - (1.0 - lam) * max_sim if step else relevance.astype(np.float64)
        gain = np.where(remaining, gain, -np.inf)
        best = float(gain.max())
        # ties go to the better ranker position (lower index)
        chosen = int(np.flatnonzero(gain >= best - 1e-12)[0])
        first_left = int(np.flatnonzero(remaining)[0])
        order.append(chosen)
        swapped.append(chosen != first_left)
        remaining[chosen] = False
        np.maximum(max_sim, sims[chosen], out=max_sim)
    return order, swapped


def disperse(sequence: list[int], level1: np.ndarray, tags: np.ndarray, k: int, *, adjacent_keys,
             max_per_cluster: int, cap_window: int) -> tuple[list[int], list[bool]]:
    """Re-order the first ``k`` places of ``sequence`` (window positions); flags mark out-of-order picks."""
    use_l1 = "semantic_id_level1" in adjacent_keys
    use_tag = "primary_hashtag" in adjacent_keys
    remaining = list(sequence)
    out, flags = [], []
    counts: Counter = Counter()

    def cap_ok(c: int, place: int) -> bool:
        return place >= cap_window or level1[c] < 0 or counts[int(level1[c])] < max_per_cluster

    def adjacent_ok(c: int) -> bool:
        if not out:
            return True
        p = out[-1]
        if use_l1 and level1[c] >= 0 and level1[c] == level1[p]:
            return False
        if use_tag and tags[c] >= 0 and tags[c] == tags[p]:
            return False
        return True

    while remaining and len(out) < k:
        place = len(out)
        pick = next((j for j, c in enumerate(remaining) if cap_ok(c, place) and adjacent_ok(c)), None)
        if pick is None:
            pick = next((j for j, c in enumerate(remaining) if cap_ok(c, place)), 0)
        chosen = remaining.pop(pick)
        out.append(chosen)
        flags.append(pick != 0)
        if level1[chosen] >= 0:
            counts[int(level1[chosen])] += 1
    return out + remaining, flags + [False] * len(remaining)


class SlatePolicy:
    def __init__(self, items: SlateItems, cfg: Mapping):
        self.items = items
        self.cfg = check_config(cfg)
        self.k = self.cfg["k"]
        self.version = config_hash(self.cfg)[:12]

    def explore_mask(self, pool, indices: np.ndarray, rows: np.ndarray) -> tuple[np.ndarray, str]:
        """Explore eligibility of the pool items at ``indices`` (their feature rows are ``rows``)."""
        cfg = self.cfg["explore"]
        routes = set(cfg["routes"])
        if routes & pool_routes(pool):
            return np.array([bool(routes & set(s)) for s in pool_sources(pool, indices)], dtype=bool), "routes"
        return self.items.freq(rows) <= cfg["fallback_max_train_freq"], "train_freq"

    def arrange(self, pool, scores, k: int | None = None) -> Slate:
        cfg = self.cfg
        k = int(k or self.k)
        items = np.asarray(pool.items, dtype=np.int64)
        scores = np.asarray(scores, dtype=np.float64)
        if len(items) != len(scores):
            raise ValueError("slate: scores must align with pool items")
        if len(set(items.tolist())) != len(items):
            raise ValueError("slate: duplicate items in the pool")
        if not np.isfinite(scores).all():
            raise ValueError("slate: non-finite ranker scores")
        n = len(items)
        k = min(k, n)
        order = ranker_order(items, scores)                     # pool indices in ranker order
        window = order[:min(cfg["window"], n)]
        wrows = self.items.rows(items[window])
        wscores = scores[window]
        span = wscores.max() - wscores.min() if len(wscores) else 0.0
        relevance = (wscores - wscores.min()) / span if span > 0 else np.ones(len(window))

        sequence = list(range(len(window)))
        mmr_flag = np.zeros(len(window), dtype=bool)
        applied = {"mmr_swaps": 0, "dispersal_swaps": 0, "explore": "off"}
        if cfg["mmr"]["enabled"] and cfg["mmr"]["lambda"] < 1.0 and len(window) > 1:
            # without dispersal only the first k picks matter; dispersal draws on the whole MMR order
            steps = len(window) if cfg["dispersal"]["enabled"] else min(k, len(window))
            picked, swapped = mmr_order(relevance, self.items.vec(wrows).astype(np.float64), cfg["mmr"]["lambda"],
                                        steps)
            chosen_set = set(picked)
            sequence = picked + [p for p in range(len(window)) if p not in chosen_set]
            mmr_flag[picked] = swapped
        disp_flag = np.zeros(len(window), dtype=bool)
        if cfg["dispersal"]["enabled"] and len(window) > 1:
            d = cfg["dispersal"]
            sequence, flags = disperse(sequence, self.items.l1(wrows), self.items.tag(wrows), k,
                                       adjacent_keys=d["adjacent_keys"], max_per_cluster=d["max_per_cluster"],
                                       cap_window=d["cap_window"])
            disp_flag[sequence] = flags
        head = [int(p) for p in sequence[:k]]                   # window positions
        reasons = ["dispersal_swap" if disp_flag[p] else "mmr_swap" if mmr_flag[p] else "rank" for p in head]

        if cfg["explore"]["enabled"]:
            applied["explore"] = self._explore(pool, window, wrows, relevance, head, reasons, k)
        head = [int(window[p]) for p in head]                   # pool indices
        applied["mmr_swaps"] = reasons.count("mmr_swap")
        applied["dispersal_swaps"] = reasons.count("dispersal_swap")

        head_idx = np.asarray(head, dtype=np.int64)
        full = np.concatenate([head_idx, order[~np.isin(order, head_idx)]])
        position = np.empty(n, dtype=np.int64)
        position[order] = np.arange(1, n + 1)
        return Slate(items=items[head_idx].tolist(), scores=scores[head_idx].tolist(),
                     sources=pool_sources(pool, head), reasons=reasons,
                     ranker_ranks=position[head_idx].tolist(), order=items[full].tolist(),
                     model_versions={"slate": self.version}, applied=applied)

    def _explore(self, pool, window, wrows, relevance, head, reasons, k) -> str:
        """Explore slot inside the slate layer's input list (the ranker's top window).
        ``head`` holds window positions and is edited in place."""
        cfg = self.cfg["explore"]
        place = cfg["position"] - 1
        if place >= k:
            return "position_outside_slate"
        eligible, _ = self.explore_mask(pool, window, wrows)
        if eligible[head].any():
            return "already_present"
        candidates = np.flatnonzero(eligible)                   # window positions, ranker order
        if not len(candidates):
            return "no_candidate"
        best = int(candidates[0])
        threshold = cfg["min_ratio"] * float(np.percentile(relevance, cfg["percentile"]))
        if relevance[best] < threshold:
            return "below_threshold"
        head.insert(place, best)
        reasons.insert(place, "explore")
        del head[k:]
        del reasons[k:]
        return "inserted"


def cold_tail(items: SlateItems, popularity: list[int], max_freq: int, size: int = 200) -> list[int]:
    """Most popular items among those seen 1..max_freq times in training (explore pool without history)."""
    freq = items.freq(items.rows(popularity))
    return [i for i, f in zip(popularity, freq) if 0 < f <= max_freq][:size]


def popularity_slate(items: SlateItems, popularity: list[int], k: int, *, exclude=(), explore: Mapping | None = None,
                     request_key: str = "", cold: list[int] | None = None) -> Slate:
    """Empty-history list (design 9.3): training popularity plus one explore slot from the cold tail,
    picked by a stable hash of the request key so anonymous requests do not all get the same item."""
    import zlib

    excluded = set(exclude)
    head = []
    for item in popularity:
        if len(head) == k:
            break
        if item not in excluded:
            head.append(item)
    reasons = ["popularity"] * len(head)
    applied = {"explore": "off"}
    if explore and explore.get("enabled") and explore["position"] <= k:
        if cold is None:
            cold = cold_tail(items, popularity, explore["fallback_max_train_freq"])
        taken = excluded | set(head)
        cold = [i for i in cold[:100] if i not in taken]
        if cold:
            pick = cold[zlib.crc32(request_key.encode("utf-8")) % len(cold)]
            place = explore["position"] - 1
            head.insert(place, pick)
            reasons.insert(place, "explore")
            del head[k:]
            del reasons[k:]
            applied["explore"] = "inserted"
    rank = {item: r for r, item in enumerate(popularity, 1)}
    freq = items.freq(items.rows(head)) if head else []
    return Slate(items=head, scores=[float(f) for f in freq], sources=[["popularity"] for _ in head], reasons=reasons,
                 ranker_ranks=[rank.get(i) for i in head], order=list(head), applied=applied)


def load_policy(items: SlateItems, cfg: Mapping[str, Any]) -> SlatePolicy:
    return SlatePolicy(items, cfg)
