"""v3-verify-ids: HaNoRec subset vs official MicroLens-50K, timestamps per (user, position)."""
from __future__ import annotations

import json
from pathlib import Path

from mmrr.v3 import contracts, paths
from mmrr.v3.data import microlens_official, ws1_config

NAME = "v3-verify-ids"
HELP = "check HaNoRec IDs against official MicroLens-50K and write data/id_map/ (WS1)"


def add_arguments(p):
    p.add_argument("--config", type=Path, default=ws1_config.DEFAULT_CONFIG)
    p.add_argument("--data-root", type=Path, default=paths.DATA_ROOT)
    p.add_argument("--output", type=Path, default=None, help="default $MMRR_OUTPUT_ROOT/v3/data/id_map")
    p.add_argument("--allow-exceptions", action="store_true", help="write the map even if some IDs do not match")
    p.add_argument("--publish", nargs="?", const=ws1_config.ARTIFACTS["id_map"], default=None, metavar="NAME",
                   help="also publish to $MMRR_SHARED_ROOT/artifacts/ws1/NAME (default name id_map)")


def run(args):
    cfg = ws1_config.load(args.config)
    output = args.output or ws1_config.id_map_dir()
    meta = microlens_official.export(args.data_root, output, cfg, allow_exceptions=args.allow_exceptions)
    result = {"output": str(output), "ok": meta["ok"], "rows": meta["n_rows"], "users": meta["n_users"],
              "match_rate_interactions": meta["match_rate_interactions"], "exceptions": meta["n_exceptions"]}
    if args.publish:
        result["published"] = str(contracts.publish(output, ws1_config.WORKSTREAM, args.publish,
                                                    note="HaNoRec -> official MicroLens-50K id map with timestamps"))
    print(json.dumps(result, indent=2))
    return 0 if meta["ok"] else 1
