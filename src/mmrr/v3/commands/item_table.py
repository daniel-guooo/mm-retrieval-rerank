"""v3-item-table: MicroLens item table (titles, hashtags, 100K category, leak-flagged likes/views)."""
from __future__ import annotations

import json
from pathlib import Path

from mmrr.v3 import contracts, paths
from mmrr.v3.data import item_table, ws1_config

NAME = "v3-item-table"
HELP = "build items/item_table/ from the subset and official MicroLens files (WS1)"


def add_arguments(p):
    p.add_argument("--config", type=Path, default=ws1_config.DEFAULT_CONFIG)
    p.add_argument("--data-root", type=Path, default=paths.DATA_ROOT)
    p.add_argument("--clip-dir", type=Path, default=None, help="CLIP cache that defines rows (default V2 cache)")
    p.add_argument("--output", type=Path, default=None, help="default $MMRR_OUTPUT_ROOT/v3/items/item_table")
    p.add_argument("--publish", nargs="?", const=ws1_config.ARTIFACTS["item_table"], default=None, metavar="NAME")


def run(args):
    cfg = ws1_config.load(args.config)
    output = args.output or ws1_config.item_table_dir()
    meta = item_table.export(args.data_root, output, cfg, clip_dir=args.clip_dir)
    result = {"output": str(output), "n_items": meta["n_items"], "leak_risk_columns": meta["leak_risk_columns"]}
    if args.publish:
        result["published"] = str(contracts.publish(output, ws1_config.WORKSTREAM, args.publish,
                                                    note="MicroLens item table + 100K comments with timestamps"))
    print(json.dumps(result, indent=2))
