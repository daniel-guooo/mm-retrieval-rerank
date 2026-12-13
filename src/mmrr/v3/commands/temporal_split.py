"""v3-temporal-split: protocol B (global 80% / 90% time quantiles, daily buckets)."""
from __future__ import annotations

import json
from pathlib import Path

from mmrr.v3 import contracts, paths
from mmrr.v3.data import temporal, ws1_config

NAME = "v3-temporal-split"
HELP = "protocol B time split and daily buckets from the WS1 id map (WS1)"


def add_arguments(p):
    p.add_argument("--config", type=Path, default=ws1_config.DEFAULT_CONFIG)
    p.add_argument("--id-map", type=Path, default=None, help="id_map directory (default local, else published)")
    p.add_argument("--output", type=Path, default=None, help="default $MMRR_OUTPUT_ROOT/v3/data/temporal")
    p.add_argument("--allow-partial", action="store_true", help="split matched users even if the id map has exceptions")
    p.add_argument("--publish", nargs="?", const=ws1_config.ARTIFACTS["temporal"], default=None, metavar="NAME")


def run(args):
    cfg = ws1_config.load(args.config)
    output = args.output or ws1_config.temporal_dir()
    meta = temporal.export(ws1_config.resolve("id_map", args.id_map), output, cfg, allow_partial=args.allow_partial)
    result = {"output": str(output), "cut_val_utc": meta["cut_val_utc"], "cut_test_utc": meta["cut_test_utc"],
              "interactions": meta["interactions"], "queries": meta["queries"]}
    if args.publish:
        result["published"] = str(contracts.publish(output, ws1_config.WORKSTREAM, args.publish,
                                                    note="protocol B time split, daily buckets"))
    print(json.dumps(result, indent=2))
