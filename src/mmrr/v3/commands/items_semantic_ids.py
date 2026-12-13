"""v3-semantic-ids: 3-level RQ-KMeans codes over item vectors (full + folds for behaviour vectors)."""
from __future__ import annotations

import json

from mmrr.v3 import contracts
from mmrr.v3.commands.items_align import folds_arg
from mmrr.v3.commands.items_build import add_common
from mmrr.v3.config import load_config
from mmrr.v3.items import align, features, semantic_ids

NAME = "v3-semantic-ids"
HELP = "WS3: RQ-KMeans semantic ids (levels x codebook) with utilization and collision stats"


def add_arguments(p):
    add_common(p)
    p.add_argument("--source", default=align.NAME, help="vectors name to cluster")
    p.add_argument("--name", default=None, help="output name (default: same as --source)")
    p.add_argument("--fold", default="all", help="all | full | 0..4; content-only sources only have full")


def run(args):
    cfg = load_config(args.config, features.SCHEMA)
    name = args.name or args.source
    meta = contracts.read_vectors(align.vector_dir(args.items_root, args.source, None))[2]
    folds = folds_arg(args.fold, cfg["folds"]) if meta.get("uses_behavior") else [None]
    for fold in folds:
        result = semantic_ids.build(align.vector_dir(args.items_root, args.source, fold),
                                    args.items_root / "semantic_ids" / name if fold is None
                                    else args.items_root / "semantic_ids" / name / f"fold{fold}",
                                    cfg, name, fold, cfg["seed"])
        print(json.dumps(result), flush=True)
