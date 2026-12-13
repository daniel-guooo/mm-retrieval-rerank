"""v3-ranker-teacher: ranker scores on every WS5 pool candidate, for WS5's prerank distillation."""
from __future__ import annotations

import json
import os
from pathlib import Path

from mmrr.v3 import paths
from mmrr.v3.commands.fit_ranker import groups_dir

NAME = "v3-ranker-teacher"
HELP = "write <run>/teacher/val/scores.npz and train/fold{k}_scores.npz aligned with WS5 pool_v1"


def add_arguments(p):
    p.add_argument("--run", required=True, help="full ranker run (validation scores; training folds without --fold-runs)")
    p.add_argument("--groups", help="run id (or path) with the WS5 validation groups (needed for val)")
    p.add_argument("--fold-runs", help="prefix of cross-fitted runs <prefix>-fold{k} (trained with exclude_folds=[k])")
    p.add_argument("--folds", default="0,1,2,3,4", help="training folds to score ('' = none)")
    p.add_argument("--threads", type=int, default=4)
    p.add_argument("--limit", type=int, help="rows per fold (smoke tests)")


def run(args):
    from mmrr.v3.ranker.scoring import teacher_scores_train, teacher_scores_val

    full = paths.stage_dir("ranker", args.run)
    output = full / "teacher"
    output.mkdir(parents=True, exist_ok=True)
    written = []
    if args.groups:
        written.append(str(teacher_scores_val(full / "best.pt", groups_dir(args.groups), output, threads=args.threads)))
    for fold in [int(f) for f in args.folds.split(",") if f.strip()]:
        model = (paths.stage_dir("ranker", f"{args.fold_runs}-fold{fold}") if args.fold_runs else full) / "best.pt"
        written.append(str(teacher_scores_train(model, fold, output, threads=args.threads, limit=args.limit)))
    path = output / "teacher.json"   # several calls (e.g. one per fold, in parallel) add to one record
    info = json.loads(path.read_text(encoding="utf-8")) if path.is_file() else {"files": []}
    info.update(full_run=args.run, fold_runs=args.fold_runs or info.get("fold_runs"),
                cross_fitted=bool(args.fold_runs or info.get("cross_fitted")))
    info["files"] = sorted(str(f.relative_to(output)) for f in output.rglob("*.npz"))   # what is on disk now
    tmp = path.with_suffix(f".{os.getpid()}.tmp")
    tmp.write_text(json.dumps(info, indent=2), encoding="utf-8")
    tmp.replace(path)
    print(json.dumps(info, indent=2))
