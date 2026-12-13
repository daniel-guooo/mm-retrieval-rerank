"""v3-temporal-sim: protocol B streaming simulation (WS8, design doc 10.1).

    python scripts/pipeline.py v3-temporal-sim --run-id ws8-tsim-s2025 --seed 2025
    python scripts/pipeline.py v3-temporal-sim --run-id ws8-tsim-s2025 --seed 2025 --modes retrain
    python scripts/pipeline.py v3-temporal-sim --run-id ws8-tsim-final-s2025 --seed 2025 --final --record

The base user model (training period, early-stopped on validation) is cached under
``$MMRR_OUTPUT_ROOT/v3/feedback/_cache`` by model-config hash and seed, so runs that only change
fine-tuning, graph, popularity or fusion keys reuse it. Base training is time-boxed by
``--max-minutes``: exit code 75 means "paused, run the same command again". Without ``--final``
only validation units are simulated; ``--final`` adds the test units (one frozen evaluation).
"""
from __future__ import annotations

import json
import time
from pathlib import Path

from mmrr.artifacts import save_json
from mmrr.v3 import contracts, paths
from mmrr.v3.config import config_hash
from mmrr.v3.data import ws1_config
from mmrr.v3.feedback import settings
from mmrr.v3.feedback import temporal_sim as T

NAME = "v3-temporal-sim"
HELP = "WS8 protocol B: static vs daily incremental vs full retrain (per-day next-day metrics)"
PAUSED = 75


def add_arguments(p):
    p.add_argument("--run-id", required=True, help="e.g. ws8-tsim-s2025")
    p.add_argument("--seed", type=int, required=True)
    p.add_argument("--modes", default="static,update_graph_pop,incremental",
                   help=f"comma list of {','.join(T.MODES)}")
    p.add_argument("--final", action="store_true", help="also simulate the test units (frozen config, once)")
    p.add_argument("--record", action="store_true", help="write reports/v3/runs/<run-id>-<mode>.json")
    p.add_argument("--config", type=Path, default=settings.CONFIG_PATH)
    p.add_argument("--set", dest="overrides", action="append", default=[], metavar="temporal.KEY=VALUE")
    p.add_argument("--threads", type=int, default=4)
    p.add_argument("--max-minutes", type=float, default=1e9, help="time box for base-model training")
    p.add_argument("--temporal-dir", type=Path, help="defaults to the WS1 protocol B split")
    p.add_argument("--clip-dir", type=Path, help="defaults to the V2 CLIP cache")
    p.add_argument("--output-root", type=Path, help="defaults to $MMRR_OUTPUT_ROOT/v3/feedback")


def pin_config(directory: Path, cfg: dict, seed: int, splits) -> None:
    path = directory / "run_config.json"
    record = {"config": cfg, "config_sha256": config_hash(cfg), "seed": seed}
    if path.exists():
        old = json.loads(path.read_text(encoding="utf-8"))
        if old["config_sha256"] != record["config_sha256"] or old["seed"] != seed:
            raise ValueError(f"{path}: run exists with another config or seed; use a new run id")
        return
    directory.mkdir(parents=True, exist_ok=True)
    save_json(path, record)


def run(args):
    import torch

    cfg = settings.load(args.config, settings.parse_overrides(args.overrides))["temporal"]
    modes = [m.strip() for m in args.modes.split(",") if m.strip()]
    unknown = sorted(set(modes) - set(T.MODES))
    if unknown:
        raise ValueError(f"unknown modes {unknown}")
    splits = ("val", "test") if args.final else ("val",)
    root = args.output_root or paths.stage_dir("feedback")
    out = root / args.run_id
    pin_config(out, cfg, args.seed, splits)
    torch.set_num_threads(args.threads)
    temporal_dir = args.temporal_dir or ws1_config.resolve("temporal")
    ctx = T.load_context(cfg, temporal_dir, root / "_cache", args.clip_dir)
    state = T.base_state(ctx, args.seed, args.threads, args.max_minutes)
    if state is None:
        print(json.dumps({"run_dir": str(out), "status": "paused (base model)"}))
        return PAUSED
    tag = "final" if args.final else "val"
    runs = {}
    for mode in T.MODES:
        path = out / f"ranks_{mode}_{tag}.parquet"
        if path.exists():
            runs[mode] = __import__("pandas").read_parquet(path)
            continue
        if mode not in modes:
            continue
        t0 = time.perf_counter()
        frame = T.simulate(ctx, mode, args.seed, splits, state)
        frame.to_parquet(path, index=False)
        runs[mode] = frame
        print(f"[{mode}] done in {time.perf_counter() - t0:.0f}s")
    summary = T.summarize(ctx, runs, splits)
    summary["base"] = {"best_epoch": state["best_epoch"], "val_static_ndcg10": state["val_static_ndcg10"],
                       "log": state["log"], "model_hash": state["model_hash"]}
    summary["units"] = [{"index": u.index, "name": u.name, "split": u.split} for u in ctx.stream.units]
    meta = {**contracts.provenance(), "config": cfg, "config_sha256": config_hash(cfg), "seed": args.seed,
            "protocol": "B", "splits": list(splits), "modes": sorted(runs), "input_sha256": ctx.hashes}
    save_json(out / f"summary_{tag}.json", summary)
    save_json(out / "meta.json", meta)
    if args.record:
        for mode, info in summary["modes"].items():
            if "pooled" not in info:
                continue
            split = "test" if args.final else "val"
            pooled = info["pooled"][split]
            final = pooled["final"]
            metrics = {"HR@10": final["HR@10"], "NDCG@10": final["NDCG@10"], "MRR": final["MRR"],
                       "Recall@400": final["Recall@400"], "HR@10_new_day": final["HR@10_new_day"],
                       "HR@10_new_train": final["HR@10_new_train"], "HR@10_seen": final["HR@10_seen"],
                       "um_NDCG@10": pooled["um"]["NDCG@10"], "um_HR@10": pooled["um"]["HR@10"],
                       "p95_ms": None}
            contracts.save_run_record({
                "run_id": f"{args.run_id}-{mode}", "workstream": "WS8", "split": split, "protocol": "B",
                "history_len": cfg["history_len"], "seed": args.seed, "metrics": metrics,
                "config_sha256": config_hash(cfg), "artifact_dir": f"v3/feedback/{args.run_id}",
                "frozen": bool(args.final), "mode": mode, "fusion": info["fusion"],
                "note": "Protocol B streaming simulation (MicroLens time split); not comparable with protocol A."})
    print(json.dumps({"run_dir": str(out), "modes": sorted(runs), "splits": list(splits)}))
    return 0
