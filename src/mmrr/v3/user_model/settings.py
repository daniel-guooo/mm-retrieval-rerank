"""Config schema of the WS4 user model (configs/v3/user_model.json) and run-time overrides.

``item_encoding`` is any subset of ``id``, ``semantic_id``, ``content`` (design doc 5.5).
``content_vectors`` / ``semantic_ids`` name their source:

- ``clip``           the frozen V2 CLIP cache (title + cover, 1024-d), ``paths.clip_cache_dir()``;
- ``ws3:<name>``     a published WS3 artifact (``artifacts/ws3/<name>``; ``fold{k}/`` used for fold models);
- ``dir:<path>``     a local contracts directory (tests and experiments only).

``seed`` and ``fold`` are not part of the config: seeds of one config share its hash.
"""
from __future__ import annotations

import json
from pathlib import Path
from typing import Mapping

from mmrr.v3 import paths
from mmrr.v3.config import load_config, validate

ENCODINGS = ("id", "semantic_id", "content")
LOSSES = ("full_softmax_ce", "bce_sampled")
TRAIN_MODES = ("auto", "window", "prefix")

SCHEMA = {
    "history_len": int,
    "loss": str,
    "bce_negatives": int,
    "item_encoding": [str],
    "content_vectors": str,
    "semantic_ids": str,
    "id_min_freq": int,
    "id_dropout": float,
    "width": int,
    "layers": int,
    "heads": int,
    "ffn_mult": int,
    "dropout": float,
    "interest_heads": int,
    "interest_weight": float,
    "interest_detach": bool,
    "interest_epochs": int,
    "interest_quota": int,
    "aux_sid_weight": float,
    "mask_seen": bool,
    "label_smoothing": float,
    "score": str,
    "temperature": float,
    "train_mode": str,
    "long_sequences": str,
    "lr": float,
    "weight_decay": float,
    "warmup_epochs": float,
    "batch_targets": int,
    "max_epochs": int,
    "patience": int,
    "exclude_history": bool,
    "bf16": bool,
    "seeds": [int],
    "folds": int,
}

# Keys added after the first runs: optional, and dropped from the resolved config when they hold their
# default, so the hashes (and checkpoints) of earlier configs stay valid.
OPTIONAL = {
    "lr_decay_epochs": (int, 0),     # > 0: cosine decay to 5% of lr over this many epochs after warmup
    "ema_decay": (float, 0.0),       # > 0: evaluate and export an exponential moving average of the weights
    "window_bucket": (bool, True),   # window mode: group users of similar length into batches (less padding)
}

CONFIG_PATH = paths.CONFIG_DIR / "user_model.json"


def get(cfg: Mapping, key: str):
    return cfg.get(key, OPTIONAL[key][1])


def check(cfg: Mapping) -> dict:
    extra = {k: cfg[k] for k in OPTIONAL if k in cfg}
    cfg = validate({k: v for k, v in cfg.items() if k not in OPTIONAL}, SCHEMA, "user_model")
    for key, value in extra.items():
        kind, default = OPTIONAL[key]
        validate({key: value}, {key: kind}, "user_model")
        if value != default:
            cfg[key] = value
    encodings = cfg["item_encoding"]
    if not encodings or any(e not in ENCODINGS for e in encodings) or len(set(encodings)) != len(encodings):
        raise ValueError(f"item_encoding must be a non-empty subset of {ENCODINGS}")
    if cfg["loss"] not in LOSSES:
        raise ValueError(f"loss must be one of {LOSSES}")
    if cfg["train_mode"] not in TRAIN_MODES:
        raise ValueError(f"train_mode must be one of {TRAIN_MODES}")
    if cfg["score"] not in ("dot", "cosine"):
        raise ValueError("score must be 'dot' or 'cosine'")
    if cfg["score"] == "cosine" and cfg["temperature"] <= 0:
        raise ValueError("cosine scoring needs a positive temperature")
    if cfg["long_sequences"] not in ("random", "last"):
        raise ValueError("long_sequences must be 'random' or 'last'")
    if not 0 <= get(cfg, "ema_decay") < 1:
        raise ValueError("ema_decay must be in [0, 1)")
    if not 1 <= cfg["history_len"] <= 50:
        raise ValueError("history_len must be within 1..50")
    if cfg["width"] % cfg["heads"]:
        raise ValueError("width must be divisible by heads")
    if "semantic_id" in encodings and not cfg["semantic_ids"]:
        raise ValueError("item_encoding uses semantic_id but no semantic_ids source is set")
    if "content" in encodings and not cfg["content_vectors"]:
        raise ValueError("item_encoding uses content but no content_vectors source is set")
    return cfg


def parse_overrides(pairs: list[str] | None) -> dict:
    """``key=value`` pairs; values are JSON when they parse, strings otherwise."""
    out = {}
    for pair in pairs or []:
        key, sep, raw = pair.partition("=")
        if not sep:
            raise ValueError(f"override {pair!r} must look like key=value")
        try:
            out[key.strip()] = json.loads(raw)
        except json.JSONDecodeError:
            out[key.strip()] = raw
    return out


def load(path: Path | None = None, overrides: Mapping | None = None) -> dict:
    return check(load_config(path or CONFIG_PATH, overrides=overrides))


def train_mode(cfg: Mapping) -> str:
    """Causal windows supervise every position at once; short caps need one sequence per query."""
    if cfg["train_mode"] != "auto":
        return cfg["train_mode"]
    return "window" if cfg["history_len"] >= 50 else "prefix"
