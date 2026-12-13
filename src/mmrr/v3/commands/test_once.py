"""v3-test-once: the single test-set evaluation of frozen V3 (design doc 11.4).

    python scripts/pipeline.py v3-test-once --rehearse   # whole procedure on validation, no test data opened
    python scripts/pipeline.py v3-test-once              # once: frozen V2, V3 mainline and the declared controls

Before anything is read from the test split: the committed ``reports/v3/frozen_v3.json`` must match the local
``outputs/v3/frozen_v3.json``, every hash in it must reproduce (``v3-freeze --check``), and no earlier test run
may exist (``reports/v3/runs/ws9-test-*.json`` or the local marker). Then every declared control is evaluated in
one process, compared with frozen V2 and with the mainline by paired bootstrap, and recorded with split=test,
frozen=true and the record's hash. The three seed chains get the same decision rule as on validation.
"""
from __future__ import annotations

import json
from pathlib import Path

from mmrr.v3 import contracts, paths

NAME = "v3-test-once"
HELP = "evaluate frozen V3, frozen V2 and the pre-declared controls on the test split, once"


def add_arguments(p):
    p.add_argument("--rehearse", action="store_true", help="run the same procedure on validation (no test reads)")
    p.add_argument("--frozen", type=Path, help="frozen record (default reports/v3/frozen_v3.json; "
                                               "with --rehearse the dry run is accepted)")
    p.add_argument("--limit", type=int, help="rehearsal only: first N validation queries")
    p.add_argument("--no-verify-artifacts", action="store_true", help="rehearsal only: trust artifact MANIFESTs")


def marker() -> Path:
    return paths.stage_dir("eval", "test") / "STARTED"


def earlier_test_runs() -> list[str]:
    return sorted(p.name for p in paths.RUNS_DIR.glob("ws9-test-*.json"))


def guard(frozen: dict, frozen_path: Path, rehearse: bool, verify_artifacts: bool) -> None:
    from mmrr.v3.release import freeze

    if not frozen.get("frozen"):
        raise PermissionError(f"{frozen_path} is not a frozen record")
    if not rehearse:
        local = freeze.output_path()
        if not local.is_file() or json.loads(local.read_text(encoding="utf-8")) != frozen:
            raise PermissionError(f"{local} is missing or differs from {frozen_path}: freeze on this machine first")
        done = earlier_test_runs()
        if done or marker().exists():
            raise PermissionError(f"the test split was already evaluated ({done or marker()}); it runs once")
    problems = freeze.verify(frozen, verify_artifacts=verify_artifacts)
    if problems:
        raise PermissionError("frozen record does not reproduce:\n  " + "\n  ".join(problems))


def run(args):
    from mmrr.v3.release import evaluate, freeze, spec

    rehearse = bool(args.rehearse)
    if not rehearse and (args.limit or args.no_verify_artifacts):
        raise ValueError("--limit and --no-verify-artifacts are for --rehearse only")
    frozen_path = args.frozen or (freeze.report_path() if not rehearse or freeze.report_path().is_file()
                                  else paths.V3_OUTPUT / "frozen_v3.dryrun.json")
    frozen = freeze.load(frozen_path)
    guard(frozen, frozen_path, rehearse, not args.no_verify_artifacts)
    split = "val" if rehearse else "test"
    cfg = frozen["release"]["config"]
    controls = frozen["controls"]
    output = paths.stage_dir("eval", "test-rehearsal" if rehearse else "test")
    if not rehearse:
        output.mkdir(parents=True, exist_ok=True)
        marker().write_text(json.dumps({"frozen_sha256": frozen["sha256"], "started_at": contracts.now()}),
                            encoding="utf-8")
    systems = evaluate.evaluate_controls(controls, cfg, split, limit=args.limit, output=output,
                                         allow_test=not rehearse)
    mainline = spec.mainline_control(cfg)["name"]
    comparison = evaluate.compare_all(systems, cfg, mainline=mainline)
    per_seed = []
    for control in controls:
        if control["kind"] == "serve" and not control.get("overrides"):
            system = next(s for s in systems if s.name == control["name"])
            per_seed.append({"seed": control["seed"], "name": system.name, "metrics": system.metrics,
                             "paired": comparison["vs_reference"][system.name], "p95_ms": None})
    decision = evaluate.decide(per_seed, cfg["decision"])
    items, _ = evaluate._slate_items()
    groups = evaluate.grouped(systems, evaluate.query_table(split, limit=args.limit), items)
    summary = {**contracts.provenance(), "split": split, "frozen_sha256": frozen["sha256"], "rehearsal": rehearse,
               "limit": args.limit, "mainline": mainline,
               "systems": {s.name: {"kind": s.kind, "seed": s.seed, "metrics": s.metrics,
                                    "fallbacks": s.info.get("fallbacks"),
                                    "fallback_levels": s.info.get("fallback_levels"),
                                    "model_versions": s.info.get("model_versions")} for s in systems},
               "comparison": comparison, "groups": groups, "per_seed": per_seed, "decision": decision,
               "note": "latency is not part of this run: see the frozen benchmark (v3-benchmark --v2-baseline)"}
    evaluate.write_summary(output / "summary.json", summary)
    print(json.dumps({"decision": decision,
                      "systems": {s.name: {k: s.metrics.get(k) for k in ("HR@10", "NDCG@10")} for s in systems},
                      "mainline_vs_v2": comparison["vs_reference"].get(mainline)}, indent=2, default=float))
    if rehearse:
        print(f"rehearsal -> {output}")
        return 0
    serve_configs = frozen["configs"]["serve_controls"]
    for system in systems:
        control = next(c for c in controls if system.name in (c["name"], f"{c['name']}_before_slate"))
        config_sha = (serve_configs[control["name"]]["config_sha256"] if control["name"] in serve_configs
                      else frozen["release"]["config_sha256"])
        record = evaluate.run_record(
            system, "test", comparison["vs_reference"].get(system.name),
            run_id=f"ws9-test-{system.name.replace('_', '-')}", history_len=50, config_sha256=config_sha,
            artifact_dir=f"v3/eval/test/{system.name}", frozen=frozen, note=control.get("note", ""))
        print(f"run record {contracts.save_run_record(record)}")
    target = paths.REPORT_DIR / "ws9-test.json"
    evaluate.write_summary(target, summary)
    print(f"summary {target}")
    return 0
