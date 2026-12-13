"""v3-leaderboard: rebuild reports/v3/leaderboard.csv from reports/v3/runs/*.json."""
from __future__ import annotations

from pathlib import Path

from mmrr.v3 import paths
from mmrr.v3.eval import leaderboard

NAME = "v3-leaderboard"
HELP = "rebuild the V3 leaderboard from committed run records"


def add_arguments(p):
    p.add_argument("--runs", type=Path, default=paths.RUNS_DIR)
    p.add_argument("--output", type=Path, default=paths.LEADERBOARD)


def run(args):
    count = leaderboard.build(args.runs, args.output)
    print(f"{count} runs -> {args.output}")
