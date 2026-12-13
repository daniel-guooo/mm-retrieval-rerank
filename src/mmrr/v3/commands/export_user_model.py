"""v3-export-user-model: check a finished WS4 run, write its run record, optionally publish it.

    python scripts/pipeline.py v3-export-user-model --run-id ws4-um-idclip-h50-s2025 --record \
        --publish user_model_idclip_h50_s2025

``--folds all`` (default) requires full + fold0..4 (what WS5/WS6 consume); ablations use ``--folds full``.
"""
from __future__ import annotations

import json
from pathlib import Path

from mmrr.v3 import contracts, paths
from mmrr.v3.user_model import export
from mmrr.v3.user_model.train import run_dir

NAME = "v3-export-user-model"
HELP = "verify a finished user-model run, write reports/v3/runs/<run_id>.json, publish to artifacts/ws4/"


def add_arguments(p):
    p.add_argument("--run-id", required=True)
    p.add_argument("--folds", choices=("all", "full"), default="all")
    p.add_argument("--record", action="store_true", help="write the run record (validation metrics)")
    p.add_argument("--publish", metavar="NAME", help="publish to $MMRR_SHARED_ROOT/artifacts/ws4/NAME")
    p.add_argument("--note", default="")
    p.add_argument("--runs-dir", type=Path, default=paths.RUNS_DIR)
    p.add_argument("--output-root", type=Path, help="defaults to $MMRR_OUTPUT_ROOT/v3/user_model/<run-id>")


def run(args):
    directory = args.output_root or run_dir(args.run_id)
    count = json.loads((directory / "run_config.json").read_text(encoding="utf-8"))["config"]["folds"]
    folds = [None] if args.folds == "full" else [None, *range(count)]
    summary = export.assemble(directory, folds)
    artifact = f"user_model/{args.run_id}"
    if args.publish:
        target = contracts.publish(directory, "WS4", args.publish, note=args.note)
        artifact = str(target.relative_to(paths.shared_root()))
    if args.record:
        path = contracts.save_run_record(export.run_record(summary, artifact, args.note), args.runs_dir)
        print(f"run record -> {path}")
    print(json.dumps({"run_id": args.run_id, "artifact_dir": artifact, "folds": list(summary["folds"]),
                      "val": {k: summary.get("val", {}).get(k) for k in ("Recall@400", "HR@10", "NDCG@10")}},
                     indent=2))
