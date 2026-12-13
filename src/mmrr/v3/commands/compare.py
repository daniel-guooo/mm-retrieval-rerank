"""v3-compare: paired bootstrap of a ranks.jsonl file against frozen V2 (validation) or another run."""
from __future__ import annotations

import json
from pathlib import Path

from mmrr.v3.eval import metrics

NAME = "v3-compare"
HELP = "paired bootstrap of per-query ranks against frozen V2 or another ranks file"


def add_arguments(p):
    p.add_argument("--variant", type=Path, required=True, help="ranks.jsonl with query_id, target, rank")
    p.add_argument("--baseline", type=Path, help="defaults to frozen V2 validation ranks")
    p.add_argument("--metric", default="HR@10")
    p.add_argument("--samples", type=int, default=2000)
    p.add_argument("--seed", type=int, default=2025)


def run(args):
    variant = metrics.by_user(metrics.read_ranks(args.variant))
    baseline = metrics.read_ranks(args.baseline, key="user") if args.baseline else metrics.v2_reference_ranks("val")
    result = metrics.paired_bootstrap(baseline, variant, args.metric, args.samples, args.seed)
    print(json.dumps(result, indent=2))
