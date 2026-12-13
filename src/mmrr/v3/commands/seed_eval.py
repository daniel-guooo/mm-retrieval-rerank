"""v3-seed-eval: the full V3 chain of each seed on validation, paired against frozen V2 (design doc 11.3).

    python scripts/pipeline.py v3-seed-eval --record --benchmark          # the three declared seed chains
    python scripts/pipeline.py v3-seed-eval --seeds 2025 --limit 300      # smoke run, no record
    python scripts/pipeline.py v3-seed-eval --all-controls                # every declared test control, on val
    python scripts/pipeline.py v3-seed-eval --chain prerank=ws5/prerank_ce_v2_s{seed} --tag ce   # interim chain

Each seed's chain is serve.json with that seed's user model, pre-ranker and ranker (configs/v3/release.json).
Writes $MMRR_OUTPUT_ROOT/v3/eval/val[-<tag>]/<system>/ (slates, ranks.jsonl) and summary.json; with --record also
reports/v3/runs/ws9-val-<system>[-<tag>].json and reports/v3/ws9-val-seeds[-<tag>].json.
"""
from __future__ import annotations

import argparse
import json
from pathlib import Path

from mmrr.v3 import contracts, paths
from mmrr.v3.config import config_hash

NAME = "v3-seed-eval"
HELP = "run each seed's full V3 chain on validation and apply the 3-seed decision rule against frozen V2"


def add_arguments(p):
    p.add_argument("--release", type=Path, help="default configs/v3/release.json")
    p.add_argument("--seeds", type=int, nargs="*", help="default: every seed with a declared serve control")
    p.add_argument("--all-controls", action="store_true", help="evaluate every declared control (test rehearsal)")
    p.add_argument("--controls", nargs="*", help="only these declared controls")
    p.add_argument("--chain", nargs="*", default=[], metavar="STAGE=TEMPLATE",
                   help="override a chain template, e.g. prerank=ws5/prerank_ce_v2_s{seed} (needs --tag)")
    p.add_argument("--tag", default="", help="suffix for outputs and run ids of a non-default chain")
    p.add_argument("--limit", type=int, help="first N validation queries (smoke; no record)")
    p.add_argument("--record", action="store_true", help="write run records and the seed summary")
    p.add_argument("--benchmark", action="store_true", help="time each serve chain (v3-benchmark --v2-baseline)")
    p.add_argument("--benchmark-users", type=int, default=200)
    p.add_argument("--output", type=Path)


def benchmark(serve_cfg: dict, name: str, directory: Path, users: int) -> dict:
    """v3-benchmark (one thread, interleaved with frozen V2) on an expanded serving config."""
    from mmrr.v3.commands import benchmark as bench

    directory.mkdir(parents=True, exist_ok=True)
    config = directory / f"serve_{name}.json"
    config.write_text(json.dumps(serve_cfg, indent=2), encoding="utf-8")
    output = directory / f"benchmark_{name}.json"
    bench.run(argparse.Namespace(config=config, users=users, warmup=15, seed=2025, k=10, threads=1,
                                 v2_baseline=True, output=output))
    return json.loads(output.read_text(encoding="utf-8"))


def selected_controls(cfg: dict, args) -> list[dict]:
    controls = cfg["controls"]
    if args.controls:
        unknown = set(args.controls) - {c["name"] for c in controls}
        if unknown:
            raise ValueError(f"unknown controls {sorted(unknown)}")
        chosen = [c for c in controls if c["name"] in args.controls]
    elif args.all_controls:
        chosen = list(controls)
    else:
        seeds = set(args.seeds or cfg["seeds"])
        chosen = [c for c in controls if c["kind"] == "serve" and not c.get("overrides") and c["seed"] in seeds]
    if not any(c["kind"] == "v2_reference" for c in chosen):
        chosen = [next(c for c in controls if c["kind"] == "v2_reference")] + chosen
    return chosen


def run(args):
    from mmrr.v3.release import evaluate, spec

    cfg = spec.load(args.release)
    if args.chain:
        if not args.tag:
            raise ValueError("--chain needs --tag so its outputs and run ids differ from the declared chain")
        for item in args.chain:
            stage, _, template = item.partition("=")
            if stage not in cfg["chain"] or not template:
                raise ValueError(f"bad --chain {item!r}: STAGE in {sorted(cfg['chain'])}")
            cfg["chain"][stage] = template
    controls = selected_controls(cfg, args)
    seeds = sorted({c["seed"] for c in controls if c["kind"] == "serve"})
    missing = {s: m for s, m in spec.missing_artifacts(cfg, seeds).items() if m}
    if missing:
        raise FileNotFoundError(f"chain artifacts not published yet: {missing}")
    suffix = f"-{args.tag}" if args.tag else ""
    output = args.output or paths.stage_dir("eval", f"val{suffix}")
    systems = evaluate.evaluate_controls(controls, cfg, "val", limit=args.limit, output=output)
    mainline = spec.mainline_control(cfg)["name"]
    comparison = evaluate.compare_all(systems, cfg, mainline=mainline)
    base = spec.base_serve(cfg)
    p95 = {}
    if args.benchmark:
        for control in controls:
            if control["kind"] == "serve":
                serve_cfg = spec.serve_config(cfg, control["seed"], control.get("overrides"), base)
                result = benchmark(serve_cfg, control["name"], output / "benchmark", args.benchmark_users)
                p95[control["name"]] = {"v3": result["v3"]["end_to_end"],
                                        "v2": result.get("v2_frozen", {}).get("end_to_end"),
                                        "stages": {k: v.get("p95_ms") for k, v in result["v3"].items()},
                                        "fallbacks": result.get("v3_fallbacks")}
    per_seed = []
    for control in controls:
        if control["kind"] == "serve" and not control.get("overrides"):
            system = next(s for s in systems if s.name == control["name"])
            per_seed.append({"seed": control["seed"], "name": system.name, "metrics": system.metrics,
                             "paired": comparison["vs_reference"][system.name],
                             "p95_ms": (p95.get(system.name) or {}).get("v3", {}).get("p95_ms")})
    decision = evaluate.decide(per_seed, cfg["decision"]) if per_seed else None
    items, _ = evaluate._slate_items()
    groups = evaluate.grouped(systems, evaluate.query_table("val", limit=args.limit), items)
    summary = {**contracts.provenance(), "split": "val", "tag": args.tag, "limit": args.limit,
               "chain": cfg["chain"], "release_sha256": config_hash(cfg),
               "systems": {s.name: {"kind": s.kind, "seed": s.seed, "metrics": s.metrics,
                                    "fallbacks": s.info.get("fallbacks"), "stage_ms": s.info.get("stage_ms"),
                                    "model_versions": s.info.get("model_versions")} for s in systems},
               "comparison": comparison, "groups": groups, "benchmark": p95, "per_seed": per_seed, "decision": decision}
    evaluate.write_summary(output / "summary.json", summary)
    print(json.dumps({"decision": decision,
                      "systems": {s.name: {k: s.metrics.get(k) for k in ("HR@10", "NDCG@10", "coverage@10")}
                                  for s in systems}}, indent=2, default=float))
    if args.record:
        if args.limit:
            raise ValueError("--record needs the full split (drop --limit)")
        for system in systems:
            if system.kind == "v2_reference":
                continue
            seed_part = f"-s{system.seed}" if system.seed is not None and f"s{system.seed}" not in system.name else ""
            run_id = f"ws9-val-{system.name.replace('_', '-')}{seed_part}{suffix}"
            control = next((c for c in controls if system.name in (c["name"], f"{c['name']}_before_slate")), {})
            serve_cfg = (spec.eval_serve_config(cfg, control, base)
                         if control.get("kind") == "serve" else {"path": control.get("path")})
            record = evaluate.run_record(
                system, "val", comparison["vs_reference"].get(system.name), run_id=run_id,
                history_len=int(base["history_len"]), config_sha256=config_hash(serve_cfg),
                artifact_dir=f"v3/eval/val{suffix}/{system.name}",
                p95_ms=(p95.get(system.name) or {}).get("v3", {}).get("p95_ms"),
                note=control.get("note", "") + (f" [chain {args.tag}: {cfg['chain']}]" if args.tag else ""))
            print(f"run record {contracts.save_run_record(record)}")
        target = paths.REPORT_DIR / f"ws9-val-seeds{suffix}.json"
        evaluate.write_summary(target, {k: v for k, v in summary.items() if k != "systems"} |
                               {"systems": {n: {"kind": s["kind"], "seed": s["seed"], "metrics": s["metrics"],
                                                "fallbacks": s["fallbacks"]}
                                            for n, s in summary["systems"].items()}})
        print(f"summary {target}")
    print(f"-> {output}")
