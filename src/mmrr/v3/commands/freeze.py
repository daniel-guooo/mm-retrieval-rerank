"""v3-freeze: write outputs/v3/frozen_v3.json and reports/v3/frozen_v3.json (design doc 11.4), or check one.

    python scripts/pipeline.py v3-freeze --dry-run     # build the record without freezing (outputs/v3/frozen_v3.dryrun.json)
    python scripts/pipeline.py v3-freeze               # freeze: refuses if serve.json is not the mainline chain
    python scripts/pipeline.py v3-freeze --check       # recompute every hash of the committed record

The record holds the sha256 of every config, weight file, index and data table the declared systems read, the
code digest, the pre-declared test controls and the decision rule. After the freeze configs do not change:
``v3-test-once`` runs ``--check`` first and refuses on any difference.
"""
from __future__ import annotations

import json
from pathlib import Path

from mmrr.v3 import paths

NAME = "v3-freeze"
HELP = "freeze V3: hash configs, weights, indexes, data and code into frozen_v3.json (or --check it)"


def add_arguments(p):
    p.add_argument("--check", action="store_true", help="verify the committed frozen_v3.json instead")
    p.add_argument("--frozen", type=Path, help="record to check (default reports/v3/frozen_v3.json)")
    p.add_argument("--dry-run", action="store_true", help="build the record without freezing")
    p.add_argument("--release", type=Path, help="dry runs only: another release config (default configs/v3/release.json)")
    p.add_argument("--no-verify-artifacts", action="store_true",
                   help="trust each artifact's MANIFEST instead of re-hashing its files (faster; not for the freeze)")


def run(args):
    from mmrr.artifacts import save_json
    from mmrr.v3.release import freeze

    verify = not args.no_verify_artifacts
    if args.check:
        record = freeze.load(args.frozen)
        problems = freeze.verify(record, verify_artifacts=verify)
        print(json.dumps({"frozen_sha256": record["sha256"], "problems": problems, "ok": not problems}, indent=2))
        return 1 if problems else 0
    if args.release and not args.dry_run:
        raise ValueError("--release is for --dry-run; the freeze uses configs/v3/release.json")
    if args.dry_run:
        record = freeze.build(args.release, verify_artifacts=verify)
        target = paths.V3_OUTPUT / "frozen_v3.dryrun.json"
        target.parent.mkdir(parents=True, exist_ok=True)
        save_json(target, record)
        print(f"dry run {record['sha256'][:12]} -> {target}")
        return 0
    if args.no_verify_artifacts:
        raise ValueError("the freeze re-hashes every artifact; drop --no-verify-artifacts")
    record = freeze.build(verify_artifacts=True)
    local, report = freeze.write(record)
    print(json.dumps({"frozen_sha256": record["sha256"], "mainline": record["mainline"],
                      "controls": [c["name"] for c in record["controls"]], "artifacts": len(record["artifacts"]),
                      "written": [str(local), str(report)]}, indent=2))
    return 0
