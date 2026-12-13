"""v3-fit-ranker: train the WS6 ranker on prepared groups (restartable per epoch)."""
from __future__ import annotations

import json
from pathlib import Path

from mmrr.v3 import paths
from mmrr.v3.commands.prepare_ranker import overrides
from mmrr.v3.ranker import settings

NAME = "v3-fit-ranker"
HELP = "train the target-attention + RankMixer ranker; early stopping on the fixed validation pool"


def add_arguments(p):
    p.add_argument("--config", type=Path, default=paths.CONFIG_DIR / "ranker.json")
    p.add_argument("--set", action="append", default=[], metavar="KEY=JSON", help="config override")
    p.add_argument("--groups", required=True, help="run id (or path) holding groups/ from v3-prepare-ranker")
    p.add_argument("--run", required=True, help="output run id under $MMRR_OUTPUT_ROOT/v3/ranker/")
    p.add_argument("--max-epochs-now", type=int, help="stop after this many epochs in this call (resume later)")
    p.add_argument("--device", default="cpu", help="cpu or cuda (EC2)")


def groups_dir(value: str) -> Path:
    path = Path(value)
    if not path.is_absolute():
        path = paths.stage_dir("ranker", value)
    return path / "groups" if (path / "groups").is_dir() else path


def run(args):
    from mmrr.v3.ranker.train import fit

    cfg = settings.load(args.config, overrides(args.set))
    record = fit(cfg, groups_dir(args.groups), paths.stage_dir("ranker", args.run),
                 max_epochs_now=args.max_epochs_now, device=args.device)
    print(json.dumps({k: record[k] for k in ("finished", "epoch", "best", "best_epoch")}, indent=2))
