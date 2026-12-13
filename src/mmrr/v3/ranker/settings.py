"""WS6 ranker configuration (configs/v3/ranker.json) and the dense feature layout.

Feature columns are grouped into tokens (design doc 8.1). The order of ``FEATURES`` is the
order of the last axis of ``features`` in every group shard and is written to its meta.json.
"""
from __future__ import annotations

from dataclasses import dataclass
from pathlib import Path

from mmrr.v3 import paths
from mmrr.v3.config import load_config

MODEL_SCHEMA = {
    "arch": str, "width": int, "heads": int, "blocks": int, "ffn_mult": int, "dropout": float,
    "item_id": str, "id_dim": int, "id_dropout": float, "content_input": bool, "target_attention": bool, "history_cap": int,
    "drop_groups": [str],
}
TRAINING_SCHEMA = {
    "lr": float, "weight_decay": float, "batch_groups": int, "epochs": int, "patience": int,
    "data": str, "data_fraction": float, "threads": int, "exclude_folds": [int],
}
SCHEMA = {
    "pool": str, "pool_artifact": str, "coarse": str, "prerank_artifact": str, "pool_k": int, "pool_history_len": int, "history_len": int,
    "candidates_per_group": int, "coarse_top": int, "shard_size": int,
    "user_model": str, "user_model_artifact": str, "vectors": str, "semantic_ids": str,
    "model": MODEL_SCHEMA, "loss": str, "hardness_alpha": float, "false_negative_cos": float,
    "sampling_correction": bool,
    "training": TRAINING_SCHEMA, "seed": int, "seeds": [int],
}

POOLS = ("v2_top400", "ws5")
COARSE = ("pool", "seq", "prerank")
USER_MODELS = ("content", "ws4")
ARCHS = ("rankmixer", "concat")
ITEM_ID = ("none", "random", "user_model")
DATA = ("all_prefixes", "last_prefix", "last_prefix_18k")

POOL_ROUTES = {
    "v2_top400": ("clip", "covisit", "transition"),
    "ws5": ("seq", "multi", "cf", "cluster", "cold", "explore"),
}
ROUTE_PARTS = ("rank_log", "score", "hit")
BASE_GROUPS = {
    "user": ["um_logit", "um_rank_pct", "um_interest_max", "history_len_log"],
    "pop": ["freq_log", "freq_bucket"],
    "match": ["aligned_max", "aligned_last", "aligned_mean", "sid_l1", "sid_l12", "sid_l123",
              "hashtag_jaccard", "category_frac", "last_transition",
              "clip_text_max", "clip_text_last", "clip_cover_max", "clip_cover_last"],
}


@dataclass(frozen=True)
class Layout:
    """Token groups and feature order for one pool type. The route token has pool-agnostic summary
    columns (pool position, number of routes, best route rank) plus one slot per route of that pool."""

    routes: tuple
    groups: dict
    features: tuple
    index: dict


def layout(pool_or_routes) -> Layout:
    """V2 pools are scored whole, so the position in the pool is a usable feature; WS5 pools reach the
    ranker after the coarse ranker cut them to 200, where the position is no longer the pool position,
    so they carry only list-independent route columns."""
    routes = tuple(POOL_ROUTES[pool_or_routes]) if isinstance(pool_or_routes, str) else tuple(pool_or_routes)
    position = ["pool_rank_log"] if routes == POOL_ROUTES["v2_top400"] else []
    route_group = ["pool_score", *position, "routes_hit", "best_rank_log",
                   *[f"{route}_{part}" for route in routes for part in ROUTE_PARTS]]
    groups = {"route": route_group, **{k: list(v) for k, v in BASE_GROUPS.items()}}
    features = tuple(name for names in groups.values() for name in names)
    return Layout(routes, groups, features, {name: i for i, name in enumerate(features)})


def from_checkpoint(blob: dict) -> Layout:
    """The layout a checkpoint was trained with (its own feature order)."""
    features = tuple(blob["features"])
    return Layout(tuple(blob.get("routes") or POOL_ROUTES["v2_top400"]), dict(blob["groups"]), features,
                  {name: i for i, name in enumerate(features)})


def select(features, source: Layout, target: Layout):
    """Re-order the last axis of ``features`` from ``source`` to ``target`` order; absent columns are zero."""
    import numpy as np

    out = np.zeros((*features.shape[:-1], len(target.features)), dtype=features.dtype)
    for name, i in target.index.items():
        if name in source.index:
            out[..., i] = features[..., source.index[name]]
    return out


V2 = layout("v2_top400")
V2_ROUTES, GROUPS, FEATURES, FEATURE_INDEX = V2.routes, V2.groups, V2.features, V2.index
MISSING_RANK = 1000  # a route that did not retrieve the candidate


POOL_SIZE = {"v2_top400": 400, "ws5": 650}   # candidates per request in each pool (WS5 pool_v1 budget)


def load(path: Path | None = None, overrides: dict | None = None) -> dict:
    cfg = load_config(path or paths.CONFIG_DIR / "ranker.json", SCHEMA)
    if overrides:
        cfg = merge(cfg, overrides)
        if "pool" in overrides and "pool_k" not in overrides:   # the sampling correction needs the pool size
            cfg["pool_k"] = POOL_SIZE[cfg["pool"]]
    check(cfg)
    return cfg


def merge(cfg: dict, overrides: dict) -> dict:
    out = dict(cfg)
    for key, value in overrides.items():
        if isinstance(value, dict) and isinstance(out.get(key), dict):
            out[key] = merge(out[key], value)
        else:
            out[key] = value
    return out


def check(cfg: dict) -> None:
    from mmrr.v3.config import validate

    validate(cfg, SCHEMA)
    m, t = cfg["model"], cfg["training"]
    if cfg["pool"] not in POOLS or cfg["user_model"] not in USER_MODELS:
        raise ValueError(f"pool must be one of {POOLS}, user_model one of {USER_MODELS}")
    if cfg["coarse"] not in COARSE:
        raise ValueError(f"coarse must be one of {COARSE}")
    if m["arch"] not in ARCHS or m["item_id"] not in ITEM_ID or t["data"] not in DATA:
        raise ValueError("unknown arch, item_id or training.data")
    if not 1 <= cfg["coarse_top"] < cfg["candidates_per_group"] <= cfg["pool_k"]:
        raise ValueError("need 1 <= coarse_top < candidates_per_group <= pool_k")
    if m["width"] % m["heads"] or m["width"] % n_tokens():
        raise ValueError(f"width must be divisible by heads and by the {n_tokens()} tokens")
    unknown = set(m["drop_groups"]) - set(layout(cfg["pool"]).groups)
    if unknown:
        raise ValueError(f"unknown feature groups {sorted(unknown)}")
    if not 0 < t["data_fraction"] <= 1 or cfg["hardness_alpha"] < 0:
        raise ValueError("data_fraction in (0, 1], hardness_alpha >= 0")


def n_tokens() -> int:
    # candidate, target attention, short, best interest + one per dense group
    return 4 + len(V2.groups)
