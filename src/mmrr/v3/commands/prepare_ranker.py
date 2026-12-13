"""v3-prepare-ranker: WS6 candidate groups (training shards + fixed validation pool)."""
from __future__ import annotations

import json
from pathlib import Path

from mmrr.v3 import paths
from mmrr.v3.ranker import settings

NAME = "v3-prepare-ranker"
HELP = "build ranker training groups (cross-fitted pools, sharded features) and the validation pool"


def add_arguments(p):
    p.add_argument("--config", type=Path, default=paths.CONFIG_DIR / "ranker.json")
    p.add_argument("--set", action="append", default=[], metavar="KEY=JSON",
                   help="config override, dotted keys allowed, e.g. history_len=5")
    p.add_argument("--run", required=True, help="output run id under $MMRR_OUTPUT_ROOT/v3/ranker/")
    p.add_argument("--folds", default="0,1,2,3,4")
    p.add_argument("--no-val", action="store_true")
    p.add_argument("--workers", type=int, default=4)
    p.add_argument("--limit", type=int, help="queries per job (smoke runs)")


def overrides(items) -> dict:
    out: dict = {}
    for item in items:
        key, _, value = item.partition("=")
        node = out
        parts = key.split(".")
        for part in parts[:-1]:
            node = node.setdefault(part, {})
        node[parts[-1]] = json.loads(value)
    return out


def run(args):
    from mmrr.v3.ranker import groups

    cfg = settings.load(args.config, overrides(args.set))
    folds = [int(k) for k in args.folds.split(",") if k != ""]
    meta = groups.prepare(cfg, paths.stage_dir("ranker", args.run), folds=folds, workers=args.workers,
                          limit=args.limit, include_val=not args.no_val)
    print(json.dumps({"run": args.run, "jobs": [{k: v for k, v in j.items() if k != "files"}
                                                for j in meta["jobs"]]}, indent=2))
