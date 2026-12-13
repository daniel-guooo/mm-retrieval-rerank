"""v3-items-eval: kNN recall of item vectors, cold-item recall, cross-fit check, semantic id quality."""
from __future__ import annotations

import json
from pathlib import Path

from mmrr.v3 import paths
from mmrr.v3.commands.items_build import add_common
from mmrr.v3.config import load_config
from mmrr.v3.items import features, quality
from mmrr.v3.items.store import ItemStore

NAME = "v3-items-eval"
HELP = "WS3: single-route kNN Recall@K (aligned vs CLIP), frequency buckets, semantic id stats"


def add_arguments(p):
    add_common(p)
    p.add_argument("--queries", type=Path, default=paths.queries_dir())
    p.add_argument("--output", type=Path, default=None, help="default: <items-root>/eval")
    p.add_argument("--vectors", nargs="+", default=["fusion_clip", "text_clip", "cover_clip", "aligned_v1"])
    p.add_argument("--splits", nargs="+", default=["val", "val_h5"])
    p.add_argument("--semantic", nargs="*", default=["aligned_v1", "clip_v1"])
    p.add_argument("--published", action="store_true", help="read the WS3 artifacts from the shared store")
    p.add_argument("--save-runs", action="store_true", help="write reports/v3/runs/ws3-knn-*.json")


def run(args):
    cfg = load_config(args.config, features.SCHEMA)
    store = ItemStore.published() if args.published else ItemStore.local(args.items_root)
    output = args.output or Path(args.items_root) / "eval"
    summary = quality.run(store, args.queries, cfg, output, args.vectors, args.splits, args.semantic,
                          save_runs=args.save_runs)
    brief = {k: {m: round(v[m], 4) for m in v if m.startswith("Recall")} for k, v in summary["knn"].items()
             if k.endswith(quality.MAIN_MODE)}
    print(json.dumps({"output": str(output), "knn_max_last": brief,
                      "cross_fit_mean": summary.get("cross_fit", {}).get("mean")}, indent=2))
