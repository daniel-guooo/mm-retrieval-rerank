"""v3-score-ranker: score the fixed validation pool with a trained ranker and compare with V2 DIN."""
from __future__ import annotations

import json
from pathlib import Path

from mmrr.v3 import contracts, paths
from mmrr.v3.commands.fit_ranker import groups_dir

NAME = "v3-score-ranker"
HELP = "write v3/ranker/<run>/scores.jsonl, ranks.jsonl and metrics.json (vs V2 DIN on the same pool)"


def add_arguments(p):
    p.add_argument("--run", required=True, help="ranker run id (directory with best.pt)")
    p.add_argument("--groups", required=True, help="run id (or path) with the validation groups")
    p.add_argument("--benchmark", type=int, default=200, help="requests for the CPU latency benchmark (0 = skip)")
    p.add_argument("--record", help="save reports/v3/runs/<id>.json with this run id")
    p.add_argument("--seed", type=int)
    p.add_argument("--publish", help="publish the run to artifacts/ws6/<name>/ after scoring")
    p.add_argument("--keep", type=int, default=200, help="WS5 pools: coarse top-k the ranker sees")
    p.add_argument("--coarse", help="WS5 pools: comma-separated coarse orders to report (first = headline); "
                                    "seq, pool, prerank (the model's prerank_artifact) or a WS5 prerank artifact name; "
                                    "default prerank (if published),seq")


def run(args):
    from mmrr.v3.ranker.scoring import export_validation, run_record
    from mmrr.v3.ranker.train import load_checkpoint

    directory = paths.stage_dir("ranker", args.run)
    report = export_validation(directory / "best.pt", groups_dir(args.groups), directory, benchmark=args.benchmark,
                               keep=args.keep, coarse=args.coarse.split(",") if args.coarse else None)
    _, blob = load_checkpoint(directory / "best.pt")
    cfg = blob["config"]
    from mmrr.v3.config import config_hash

    report["config_sha256"] = config_hash(cfg)
    contracts.save_json(directory / "metrics.json", report)
    if args.record:
        record = run_record(args.record, report, cfg, f"v3/ranker/{args.run}", args.seed or cfg["seed"])
        print(contracts.save_run_record(record))
    if args.publish:
        from mmrr.v3.ranker.scoring import publish_run

        print(publish_run(directory, args.publish, f"WS6 ranker run {args.run}"))
    out = {"metrics": {k: report["metrics"][k] for k in ("HR@10", "NDCG@10", "cond_HR@10")},
           "v2_frozen": report["v2_frozen"],
           "paired": {k: {f: round(v[f], 5) for f in ("diff", "ci_low", "ci_high")}
                      for k, v in report["paired_vs_v2"].items()},
           "latency": report.get("latency")}
    print(json.dumps(out, indent=2))
