"""v3-align: behaviour-aligned item vectors (full + one per fold), resumable per version."""
from __future__ import annotations

import json

from mmrr.v3.commands.items_build import add_common
from mmrr.v3.config import load_config
from mmrr.v3.items import align, features
from mmrr.v3.items.behavior import TrainingBehavior

NAME = "v3-align"
HELP = "WS3: QARM-style InfoNCE aligner; writes vectors/aligned_v1 and fold{k}/"


def add_arguments(p):
    add_common(p)
    p.add_argument("--fold", default="all", help="all | full | 0..4 (comma separated)")
    p.add_argument("--name", default=align.NAME)
    p.add_argument("--model-seed", type=int, default=None,
                   help="seed replicate (init + sampling only; folds stay on the config seed)")


def folds_arg(value: str, folds: int) -> list:
    if value == "all":
        return [None, *range(folds)]
    return [None if part == "full" else int(part) for part in value.split(",")]


def run(args):
    cfg = load_config(args.config, features.SCHEMA)
    behavior = TrainingBehavior.load(args.data_root, cfg["dataset"], cfg["folds"], cfg["seed"])
    for fold in folds_arg(args.fold, cfg["folds"]):
        label = "full" if fold is None else f"fold{fold}"
        result = align.run(args.data_root, args.items_root, cfg, fold, args.name,
                           log=lambda m, label=label: print(f"[{label}] {m}", flush=True), behavior=behavior,
                           model_seed=args.model_seed)
        print(json.dumps(result), flush=True)
