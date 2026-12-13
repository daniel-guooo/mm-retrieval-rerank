"""Schema and loader for ``configs/v3/retrieval.json``."""
from __future__ import annotations

from pathlib import Path
from typing import Mapping

from mmrr.v3 import paths
from mmrr.v3.config import load_config, validate

ROUTES = ("seq", "multi", "cf", "cluster", "cold", "explore")
ABLATION_ROUTES = ("clip", "two_tower")

SCHEMA = {
    "quotas": dict,
    "multi_interests": int,
    "multi_per_interest": int,
    "multi_source": str,
    "prerank_keep": int,
    "budget": int,
    "rrf_constant": int,
    "rrf_weights": dict,
    "user_model": {"kind": str, "artifact": str},
    "item_vectors": str,
    "semantic_ids": str,
    "cf": {"recent": int, "decay": float, "weights": {"covisit": float, "transition": float}, "depth": float},
    "cluster": {"level": int, "seq_window": int, "deficit_ratio": float, "max_clusters": int},
    "cold": {"max_freq": int, "w_max": float, "w_last": float, "history": int, "sources": dict},
    "explore": {"max_freq": int, "level": int},
}

CONFIG_PATH = paths.CONFIG_DIR / "retrieval.json"


def load(path: Path | None = None, overrides: Mapping | None = None) -> dict:
    return check(load_config(path or CONFIG_PATH, SCHEMA, overrides))


def check(cfg: dict) -> dict:
    cfg = validate(cfg, SCHEMA, "retrieval")
    unknown = sorted(set(cfg["quotas"]) - set(ROUTES) - set(ABLATION_ROUTES))
    if unknown:
        raise KeyError(f"retrieval.quotas: unknown routes {unknown}")
    if any(not isinstance(v, int) or v < 0 for v in cfg["quotas"].values()):
        raise ValueError("retrieval.quotas must be non-negative integers")
    if cfg["multi_source"] not in ("auto", "model", "clusters"):
        raise ValueError("retrieval.multi_source must be auto, model or clusters")
    bad = sorted(set(cfg["rrf_weights"]) - set(ROUTES) - set(ABLATION_ROUTES))
    if bad or any(not isinstance(v, (int, float)) or v < 0 for v in cfg["rrf_weights"].values()):
        raise ValueError(f"retrieval.rrf_weights: unknown routes {bad} or negative weights")
    if cfg["quotas"].get("multi", 0) > cfg["multi_interests"] * cfg["multi_per_interest"]:
        raise ValueError("multi quota exceeds multi_interests * multi_per_interest")
    return cfg


def apply_overrides(cfg: dict, pairs: list[str]) -> dict:
    """``key.sub=value`` overrides (value parsed as JSON), e.g. ``quotas.cf=100``."""
    import copy
    import json

    cfg = copy.deepcopy(cfg)
    for pair in pairs or []:
        key, _, value = pair.partition("=")
        node = cfg
        parts = key.split(".")
        for part in parts[:-1]:
            node = node[part]
        node[parts[-1]] = json.loads(value)
    return cfg
