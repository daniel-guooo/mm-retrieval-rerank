"""v3-build-items: item table, hashtag vocabulary and CLIP vectors under $MMRR_OUTPUT_ROOT/v3/items/."""
from __future__ import annotations

import json
from pathlib import Path

from mmrr.v3 import paths
from mmrr.v3.config import load_config
from mmrr.v3.items import features

NAME = "v3-build-items"
HELP = "WS3: item table, hashtag bag of words and raw CLIP vectors in contract form"


def add_common(p):
    p.add_argument("--config", type=Path, default=paths.CONFIG_DIR / "items.json")
    p.add_argument("--data-root", type=Path, default=paths.DATA_ROOT)
    p.add_argument("--items-root", type=Path, default=paths.stage_dir("items"))


def add_arguments(p):
    add_common(p)
    p.add_argument("--output-root", type=Path, default=paths.OUTPUT_ROOT, help="holds the CLIP cache")


def run(args):
    cfg = load_config(args.config, features.SCHEMA)
    summary = features.build(args.data_root, args.output_root, args.items_root, cfg)
    print(json.dumps({"items_root": str(args.items_root), **summary}, indent=2))
