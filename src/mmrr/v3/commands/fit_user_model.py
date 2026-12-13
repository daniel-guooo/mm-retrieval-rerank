"""v3-fit-user-model: train the WS4 user model (full and/or fold models), resumable and time-boxed.

    python scripts/pipeline.py v3-fit-user-model --run-id ws4-um-idclip-h50-s2025 --seed 2025 --fold all

Each call trains for at most ``--max-minutes`` and checkpoints after every epoch. Exit code 0 means
every requested fold is finished, 75 means "paused, run the same command again". Fold k trains on
the training users outside fold k (cross-fitting for WS5/WS6); ``full`` uses every training user.
"""
from __future__ import annotations

import json
import time
from pathlib import Path

from mmrr.v3.user_model import settings
from mmrr.v3.user_model.train import PAUSED, Trainer, fold_name, run_dir, write_run_config

NAME = "v3-fit-user-model"
HELP = "train the causal Transformer user model (full softmax CE); resumable"


def add_arguments(p):
    p.add_argument("--run-id", required=True, help="e.g. ws4-um-idclip-h50-s2025")
    p.add_argument("--seed", type=int, required=True)
    p.add_argument("--fold", default="full", help="full, 0..4, folds (all five) or all (full + five)")
    p.add_argument("--config", type=Path, default=settings.CONFIG_PATH)
    p.add_argument("--set", dest="overrides", action="append", default=[], metavar="KEY=VALUE",
                   help="override a config key (JSON value), repeatable")
    p.add_argument("--max-minutes", type=float, default=9.0)
    p.add_argument("--fold-epochs", type=int, default=None,
                   help="cap fold models at this many epochs (default: the finished full model's best epoch)")
    p.add_argument("--threads", type=int, default=4)
    p.add_argument("--device", default="cpu")
    p.add_argument("--output-root", type=Path, help="defaults to $MMRR_OUTPUT_ROOT/v3/user_model/<run-id>")
    p.add_argument("--queries-dir", type=Path, help="defaults to $MMRR_OUTPUT_ROOT/v3/data/queries")
    p.add_argument("--clip-dir", type=Path, help="defaults to the V2 CLIP cache")


def requested_folds(value: str, count: int) -> list[int | None]:
    if value == "full":
        return [None]
    if value == "folds":
        return list(range(count))
    if value == "all":
        return [None, *range(count)]
    fold = int(value)
    if not 0 <= fold < count:
        raise ValueError(f"fold must be within 0..{count - 1}")
    return [fold]


def full_best_epoch(directory: Path) -> int | None:
    """Fold models train for as many epochs as the finished full model needed (no patience tail)."""
    meta = directory / "full" / "meta.json"
    if not meta.exists():
        return None
    return int(json.loads(meta.read_text(encoding="utf-8"))["best_epoch"])


def run(args):
    cfg = settings.load(args.config, settings.parse_overrides(args.overrides))
    directory = args.output_root or run_dir(args.run_id)
    write_run_config(directory, cfg, args.seed)
    start = time.perf_counter()
    status = {}
    blocked = False
    for fold in requested_folds(args.fold, cfg["folds"]):
        remaining = args.max_minutes - (time.perf_counter() - start) / 60
        # folds run strictly in order: a paused fold (or an unfinished full model, whose best epoch caps
        # the folds) leaves the rest pending, so no fold starts early with the wrong epoch cap
        if blocked or remaining <= 0.5:
            status[fold_name(fold)] = "pending"
            continue
        cap = None
        if fold is not None:
            cap = args.fold_epochs or full_best_epoch(directory)
            if cap is None and (directory / "full").exists():
                status[fold_name(fold)] = "pending"      # wait for the full model's best epoch
                blocked = True
                continue
        trainer = Trainer(cfg, args.seed, fold, directory / fold_name(fold), threads=args.threads,
                          device=args.device, queries_dir=args.queries_dir, clip_dir=args.clip_dir,
                          max_epochs=cap)
        status[fold_name(fold)] = trainer.run(remaining - 0.25)
        blocked = status[fold_name(fold)] == "paused"
    print(json.dumps({"run_dir": str(directory), "status": status}))
    return 0 if all(v in ("done", "exists") for v in status.values()) else PAUSED
