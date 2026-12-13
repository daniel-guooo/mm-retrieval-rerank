"""Config of WS8 (configs/v3/feedback.json): one section per command family.

``temporal``  protocol B streaming simulation (v3-temporal-sim)
``kuairand``  protocol C multi-task model and score fusion (v3-kuairand-fit / v3-kuairand-fuse)

Overrides use ``--set section.key=value`` (JSON values). Seeds are CLI arguments and not hashed.
"""
from __future__ import annotations

import json
from pathlib import Path
from typing import Mapping

from mmrr.v3 import paths
from mmrr.v3.config import load_config, validate

CONFIG_PATH = paths.CONFIG_DIR / "feedback.json"

TEMPORAL = {
    "history_len": int,
    "item_encoding": [str],
    "id_min_freq": int,
    "id_dropout": float,
    "width": int,
    "layers": int,
    "heads": int,
    "ffn_mult": int,
    "dropout": float,
    "temperature": float,
    "time_bias": bool,
    "time_buckets": int,
    "mask_seen": bool,
    "lr": float,
    "weight_decay": float,
    "warmup_epochs": float,
    "lr_decay_epochs": int,
    "ema_decay": float,
    "batch_targets": int,
    "max_epochs": int,
    "patience": int,
    "bf16": bool,
    "finetune_lr": float,
    "finetune_epochs": int,
    "finetune_batch": int,
    "graph_window": int,
    "graph_recent": int,
    "graph_half_life_days": float,
    "pop_half_life_days": float,
    "fusion_graph_weights": [float],
    "fusion_pop_weights": [float],
    "retrain_units": [str],
    "bootstrap_samples": int,
    "seeds": [int],
}

KUAIRAND = {
    "train_period": str,
    "history_len": int,
    "emb_dim": int,
    "arch": str,
    "experts": int,
    "shared_experts": int,
    "expert_hidden": [int],
    "tower_hidden": [int],
    "dropout": float,
    "tasks": [str],
    "task_weights": {"click": float, "long_view": float, "like": float, "hate": float, "watch": float},
    "lr": float,
    "weight_decay": float,
    "batch_size": int,
    "max_epochs": int,
    "patience": int,
    "fusion_init": {"long_view": float, "like": float, "watch": float, "hate": float},
    "fusion_transform": str,
    "fusion_grid": {"long_view": [float], "like": [float], "watch": [float], "hate": [float]},
    "fusion_k": int,
    "bootstrap_samples": int,
    "seeds": [int],
}

SCHEMA = {"temporal": TEMPORAL, "kuairand": KUAIRAND}
ARCHS = ("shared_bottom", "mmoe", "ple", "rankmixer")
TASKS = ("click", "long_view", "like", "hate", "watch")
TRANSFORMS = ("rank", "log", "linear")


def check(cfg: Mapping) -> dict:
    cfg = validate(cfg, SCHEMA, "feedback")
    t, k = cfg["temporal"], cfg["kuairand"]
    if not set(t["item_encoding"]) <= {"id", "content"} or not t["item_encoding"]:
        raise ValueError("temporal.item_encoding must be a non-empty subset of id, content")
    if t["width"] % t["heads"]:
        raise ValueError("temporal.width must be divisible by heads")
    if not 1 <= t["history_len"] <= 50:
        raise ValueError("temporal.history_len must be within 1..50")
    if k["arch"] not in ARCHS:
        raise ValueError(f"kuairand.arch must be one of {ARCHS}")
    if not k["tasks"] or any(x not in TASKS for x in k["tasks"]):
        raise ValueError(f"kuairand.tasks must be a subset of {TASKS}")
    if k["train_period"] not in ("pre_eval", "all"):
        raise ValueError("kuairand.train_period must be pre_eval or all")
    if k["fusion_transform"] not in TRANSFORMS:
        raise ValueError(f"kuairand.fusion_transform must be one of {TRANSFORMS}")
    return cfg


def parse_overrides(pairs: list[str] | None) -> dict:
    """``section.key=value`` pairs -> nested overrides (values parsed as JSON when possible)."""
    out: dict = {}
    for pair in pairs or []:
        key, sep, raw = pair.partition("=")
        if not sep or "." not in key:
            raise ValueError(f"override {pair!r} must look like section.key=value")
        section, _, name = key.strip().partition(".")
        try:
            value = json.loads(raw)
        except json.JSONDecodeError:
            value = raw
        out.setdefault(section, {})[name] = value
    return out


def load(path: Path | None = None, overrides: Mapping | None = None) -> dict:
    raw = load_config(path or CONFIG_PATH)
    raw = {s: {k: v for k, v in body.items() if not str(k).startswith("_")} for s, body in raw.items()}
    for section, values in (overrides or {}).items():
        if section not in raw:
            raise KeyError(f"unknown config section {section!r}")
        raw[section] = {**raw[section], **values}
    return check(raw)
