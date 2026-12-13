"""v3-prepare-queries: protocol A query tables under $MMRR_OUTPUT_ROOT/v3/data/queries/."""
from __future__ import annotations

import json
from pathlib import Path

from mmrr.v3 import paths
from mmrr.v3.config import load_config
from mmrr.v3.data import queries

NAME = "v3-prepare-queries"
HELP = "build protocol A train/val/test query tables (parquet)"


def add_arguments(p):
    p.add_argument("--config", type=Path, default=paths.CONFIG_DIR / "queries.json")
    p.add_argument("--data-root", type=Path, default=paths.DATA_ROOT)
    p.add_argument("--output", type=Path, default=paths.queries_dir())


def run(args):
    cfg = load_config(args.config, queries.SCHEMA)
    meta = queries.export(args.data_root, args.output, cfg)
    print(json.dumps({"output": str(args.output), "counts": meta["counts"],
                      "truncated_val_users": meta["truncated_val_users"]}, indent=2))
