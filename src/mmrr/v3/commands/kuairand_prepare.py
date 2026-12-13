"""v3-kuairand-prepare: protocol C tables from KuaiRand-Pure."""
from __future__ import annotations

import json
from pathlib import Path

from mmrr.v3 import contracts, paths
from mmrr.v3.data import kuairand, ws1_config

NAME = "v3-kuairand-prepare"
HELP = "KuaiRand-Pure queries, labels, click histories and item table for protocol C (WS1)"


def add_arguments(p):
    p.add_argument("--config", type=Path, default=ws1_config.DEFAULT_CONFIG)
    p.add_argument("--data-root", type=Path, default=paths.DATA_ROOT)
    p.add_argument("--output", type=Path, default=None, help="default $MMRR_OUTPUT_ROOT/v3/data/kuairand")
    p.add_argument("--publish", nargs="?", const=ws1_config.ARTIFACTS["kuairand"], default=None, metavar="NAME")


def run(args):
    cfg = ws1_config.load(args.config)
    output = args.output or ws1_config.kuairand_dir()
    meta = kuairand.export(args.data_root, output, cfg)
    report = json.loads((output / "report.json").read_text(encoding="utf-8"))
    result = {"output": str(output), "checks_passed": meta["checks_passed"], "checks": report["checks"],
              "rows": {s: v["rows"] for s, v in report["splits"].items()}}
    if args.publish:
        result["published"] = str(contracts.publish(output, ws1_config.WORKSTREAM, args.publish,
                                                    note="protocol C KuaiRand-Pure tables"))
    print(json.dumps(result, indent=2))
    return 0 if meta["checks_passed"] else 1
