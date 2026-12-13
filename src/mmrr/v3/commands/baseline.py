"""v3-baseline: train and evaluate one WS2 baseline on protocol A validation (full-catalog ranks)."""
from __future__ import annotations

import json
from pathlib import Path

import torch

from mmrr.v3.baselines import runner

NAME = "v3-baseline"
HELP = "WS2 baselines: pop, itemknn, gru4rec, sasrec_ce, sasrec_bce, bert4rec, hstu"


def _value(text: str):
    try:
        return json.loads(text)
    except json.JSONDecodeError:
        return text


def add_arguments(p):
    p.add_argument("--model", required=True, choices=runner.MODELS)
    p.add_argument("--history", type=int, default=50, choices=(50, 5), help="history cap: val (50) or val_h5 (5)")
    p.add_argument("--seed", type=int, default=2025)
    p.add_argument("--grid", type=int, help="tuning point index in configs/v3/baselines.json grids")
    p.add_argument("--set", action="append", default=[], metavar="KEY=VALUE", help="override one parameter")
    p.add_argument("--tag", help="extra run-id part, e.g. t03 for tuning point 3")
    p.add_argument("--record", action="store_true", help="write reports/v3/runs/<run_id>.json (final runs)")
    p.add_argument("--reuse", help="run id of a finished tuning run with the same config and seed")
    p.add_argument("--max-minutes", type=float, help="pause after this many minutes; rerun to resume")
    p.add_argument("--threads", type=int, default=4)
    p.add_argument("--config", type=Path, default=runner.CONFIG)


def run(args):
    torch.set_num_threads(args.threads)
    overrides = {}
    for item in args.set:
        key, _, value = item.partition("=")
        overrides[key] = _value(value)
    tag = args.tag if args.tag is not None else (f"t{args.grid:02d}" if args.grid is not None else None)
    result = runner.run(args.model, args.history, args.seed, overrides=overrides, grid_index=args.grid, tag=tag,
                        record=args.record, max_minutes=args.max_minutes, config_path=args.config,
                        reuse=args.reuse)
    if result["status"] == "paused":
        return 3
    print(json.dumps({"run_id": result["run_id"], **{k: round(v, 5) for k, v in result["metrics"].items()}},
                     indent=2))
    return 0
