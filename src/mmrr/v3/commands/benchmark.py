"""v3-benchmark: single-thread per-stage latency of recommend() (design doc 9.2), with frozen V2 alongside.

Same protocol as V2: one machine, one thread, 200 validation users after 15 warm-up queries, models and
vectors loaded before timing. ``--v2-baseline`` times the frozen V2 pipeline on the same requests in the same
process, interleaved request by request, so the two are comparable on any machine.
"""
from __future__ import annotations

import json
import logging
import platform
import random
from collections import Counter
from pathlib import Path

import numpy as np

from mmrr.v3 import contracts, paths

NAME = "v3-benchmark"
HELP = "time recommend() per stage (P50/P95, one thread, 200 validation users, 15 warm-up)"


def add_arguments(p):
    p.add_argument("--config", type=Path, default=paths.CONFIG_DIR / "serve.json")
    p.add_argument("--users", type=int, default=200)
    p.add_argument("--warmup", type=int, default=15)
    p.add_argument("--seed", type=int, default=2025)
    p.add_argument("--k", type=int, default=10)
    p.add_argument("--threads", type=int, default=1)
    p.add_argument("--v2-baseline", action="store_true", help="also time frozen V2 on the same users")
    p.add_argument("--output", type=Path, help="default $MMRR_OUTPUT_ROOT/v3/slate/benchmark/<seed>-<users>.json")


def summary(values_ms) -> dict:
    values = np.asarray(values_ms, dtype=np.float64)
    if not len(values):
        return {}
    p50, p95, p99 = np.percentile(values, [50, 95, 99])
    return {"n": int(len(values)), "mean_ms": float(values.mean()), "p50_ms": float(p50), "p95_ms": float(p95),
            "p99_ms": float(p99), "max_ms": float(values.max())}


def cohort(users: int, warmup: int, seed: int):
    table = contracts.read_queries(paths.queries_dir() / "val.parquet", "val").sort_values("query_id")
    rows = list(zip(table["query_id"], table["history"]))
    if users + warmup > len(rows):
        raise ValueError("benchmark sample does not fit the validation split")
    return random.Random(seed).sample(rows, warmup + users)


def run(args):
    import torch
    from threadpoolctl import threadpool_limits

    from mmrr.v3.serve import STAGES, Recommender

    logging.basicConfig(level=logging.ERROR)
    torch.set_num_threads(args.threads)
    sample = cohort(args.users, args.warmup, args.seed)
    out = {"protocol": {"users": args.users, "warmup": args.warmup, "seed": args.seed, "k": args.k,
                        "threads": args.threads, "split": "val", "machine": platform.platform(),
                        "processor": platform.processor() or platform.machine(), "cpu_count": __import__("os").cpu_count()}}
    with threadpool_limits(args.threads):
        recommender = Recommender.from_config(args.config)
        cfg = recommender.cfg
        v2 = load_v2(cfg, args) if args.v2_baseline else None
        times = {stage: [] for stage in STAGES}
        v2_times = {name: [] for name in V2_STAGES}
        fallbacks, levels, v2_versions = Counter(), Counter(), Counter()
        for index, (query_id, history) in enumerate(sample):
            # V3 and V2 serve the same request back to back, alternating which goes first, so machine
            # noise (shared cloud CPUs) hits both alike
            for system in (("v3", "v2") if index % 2 == 0 else ("v2", "v3")):
                if system == "v2" and v2 is not None:
                    response = v2.recommend(str(query_id), list(history)[-v2.length:], cfg["v2"].get("k", 400), args.k)
                    if index >= args.warmup:
                        for name in V2_STAGES:
                            v2_times[name].append(response["timing_ms"][name])
                        v2_versions[response["model_version"][:12]] += 1
                elif system == "v3":
                    slate = recommender.recommend(list(history), args.k, request_id=str(query_id))
                    if len(slate.items) != args.k:
                        raise RuntimeError(f"{query_id}: {len(slate.items)} items instead of {args.k}")
                    if index >= args.warmup:
                        for stage in STAGES:
                            times[stage].append(slate.timing_ms.get(stage, 0.0))
                        fallbacks.update(slate.fallbacks)
                        levels[slate.fallback_level] += 1
        out["v3"] = {stage: summary(values) for stage, values in times.items()}
        out["v3_fallbacks"] = dict(fallbacks)
        out["v3_fallback_levels"] = {str(k): v for k, v in sorted(levels.items())}
        out["v3_model_versions"] = slate.model_versions
        out["latency_budget_ms"] = cfg["latency_budget_ms"]
        out["within_budget"] = out["v3"]["end_to_end"]["p95_ms"] < cfg["latency_budget_ms"]
        if v2 is not None:
            out["v2_frozen"] = {**{name: summary(values) for name, values in v2_times.items()},
                                "ranker_versions": dict(v2_versions)}
            diff = np.asarray(times["end_to_end"]) - np.asarray(v2_times["end_to_end"])
            out["v3_minus_v2_end_to_end_ms"] = {"mean": float(diff.mean()), "p50": float(np.median(diff))}
    output = args.output or paths.stage_dir("slate") / "benchmark" / f"s{args.seed}-u{args.users}.json"
    output.parent.mkdir(parents=True, exist_ok=True)
    payload = {**contracts.provenance(), **out}
    output.write_text(json.dumps(payload, indent=2), encoding="utf-8")
    print(json.dumps({key: out[key] for key in out if key != "protocol"}, indent=2))
    print(f"-> {output}")


V2_STAGES = ("retrieval", "ranking", "slate", "end_to_end")


def load_v2(cfg, args):
    """Frozen V2 pipeline (three routes + E2 DIN, no slate threshold), as benchmark-v2 serves it."""
    from mmrr.recommend_v2 import load_pipeline
    from mmrr.v2_config import load_config
    from mmrr.v3.serve import resolve

    spec = cfg["v2"]
    return load_pipeline(spec["dataset"], resolve(spec["cache"]), load_config(resolve(spec["v2_config"])),
                         checkpoint=None, index=None, interest=resolve(spec["interest"]),
                         towers=resolve(spec["towers"]), lightgbm=resolve(spec.get("lightgbm")), threshold=None,
                         window=50, threads=args.threads, retriever="v2-hybrid")
