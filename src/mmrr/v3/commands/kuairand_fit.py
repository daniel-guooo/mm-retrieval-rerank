"""v3-kuairand-fit: protocol C multi-task model on KuaiRand-Pure (WS8, design doc 10.2).

    python scripts/pipeline.py v3-kuairand-fit --run-id ws8-kr-mmoe-s2025 --seed 2025
    python scripts/pipeline.py v3-kuairand-fit --run-id ws8-kr-ple-s2025 --seed 2025 --set kuairand.arch='"ple"'
    python scripts/pipeline.py v3-kuairand-fit --run-id ws8-kr-final-s2025 --seed 2025 --final --record

Trains on the standard logs (``kuairand.train_period``), early-stops on the random-exposure validation
dates, writes ``preds_val.parquet`` and ``metrics_val.json`` (``--final``: also the test dates, once).
Time-boxed by ``--max-minutes`` (exit 75 = paused, run again). Prepared features are cached under
``$MMRR_OUTPUT_ROOT/v3/feedback/_cache``.
"""
from __future__ import annotations

import json
import pickle
from pathlib import Path

import torch

from mmrr.artifacts import save_json, sha256
from mmrr.v3 import contracts, paths
from mmrr.v3.config import config_hash
from mmrr.v3.data import ws1_config
from mmrr.v3.feedback import kuairand_mt as KMT
from mmrr.v3.feedback import settings

NAME = "v3-kuairand-fit"
HELP = "WS8 protocol C: multi-task ranker (click, long view, like, hate, D2Q watch time) on KuaiRand"
PAUSED = 75


def add_arguments(p):
    p.add_argument("--run-id", required=True)
    p.add_argument("--seed", type=int, required=True)
    p.add_argument("--final", action="store_true", help="also predict and score the test dates (once)")
    p.add_argument("--record", action="store_true", help="write reports/v3/runs/<run-id>-<split>.json")
    p.add_argument("--publish", default=None, metavar="NAME", help="publish model + predictions to artifacts/ws8/NAME")
    p.add_argument("--config", type=Path, default=settings.CONFIG_PATH)
    p.add_argument("--set", dest="overrides", action="append", default=[], metavar="kuairand.KEY=VALUE")
    p.add_argument("--threads", type=int, default=4)
    p.add_argument("--max-minutes", type=float, default=1e9)
    p.add_argument("--kuairand-dir", type=Path, help="defaults to the WS1 protocol C output")
    p.add_argument("--output-root", type=Path, help="defaults to $MMRR_OUTPUT_ROOT/v3/feedback")


def prepared(directory: Path, cfg: dict, cache_root: Path) -> KMT.Prepared:
    key = config_hash({"train_period": cfg["train_period"], "history_len": cfg["history_len"],
                       "meta": sha256(directory / "meta.json"), "code": 1})[:12]
    path = cache_root / f"kuairand_prep_{key}.pkl"
    if path.exists():
        with open(path, "rb") as stream:
            return pickle.load(stream)
    prep = KMT.prepare(directory, cfg)
    cache_root.mkdir(parents=True, exist_ok=True)
    tmp = path.with_name(path.name + ".tmp")
    with open(tmp, "wb") as stream:
        pickle.dump(prep, stream, protocol=pickle.HIGHEST_PROTOCOL)
    tmp.replace(path)
    return prep


def run(args):
    cfg = settings.load(args.config, settings.parse_overrides(args.overrides))["kuairand"]
    torch.set_num_threads(args.threads)
    root = args.output_root or paths.stage_dir("feedback")
    out = root / args.run_id
    out.mkdir(parents=True, exist_ok=True)
    pin = out / "run_config.json"
    record = {"config": cfg, "config_sha256": config_hash(cfg), "seed": args.seed}
    if pin.exists():
        old = json.loads(pin.read_text(encoding="utf-8"))
        if old["config_sha256"] != record["config_sha256"] or old["seed"] != args.seed:
            raise ValueError(f"{pin}: run exists with another config or seed; use a new run id")
    else:
        save_json(pin, record)
    directory = args.kuairand_dir or ws1_config.resolve("kuairand")
    prep = prepared(directory, cfg, root / "_cache")
    if not (out / "model.pt").exists():
        model, state = KMT.fit(prep, cfg, args.seed, checkpoint=out / "checkpoint.pt", max_minutes=args.max_minutes)
        if state["status"] != "done":
            print(json.dumps({"run_dir": str(out), "status": "paused", "epoch": state["epoch"]}))
            return PAUSED
        torch.save({"state": model.state_dict(), "config": cfg, "seed": args.seed, "best_epoch": state["best_epoch"],
                    "log": state["log"], "duration_edges_ms": prep.info["duration_edges_ms"]}, out / "model.pt")
        (out / "checkpoint.pt").unlink(missing_ok=True)
    saved = torch.load(out / "model.pt", map_location="cpu", weights_only=False)
    model = KMT.MultiTaskRanker(prep, cfg)
    model.load_state_dict(saved["state"])
    splits = ["val", "test"] if args.final else ["val"]
    results = {}
    for split in splits:
        preds = KMT.predict(model, prep.rows[split])
        frame = KMT.prediction_frame(prep, split, preds)
        frame.to_parquet(out / f"preds_{split}.parquet", index=False)
        results[split] = KMT.evaluate(prep, prep.rows[split], preds, args.seed)
        save_json(out / f"metrics_{split}.json", results[split])
    meta = {**contracts.provenance(), "config": cfg, "config_sha256": config_hash(cfg), "seed": args.seed,
            "protocol": "C", "splits": splits, "best_epoch": saved["best_epoch"], "log": saved["log"],
            "data": prep.info, "metrics": results,
            "files": {p.name: sha256(p) for p in sorted(out.glob("*.parquet"))} | {"model.pt": sha256(out / "model.pt")}}
    save_json(out / "meta.json", meta)
    if args.record:
        for split, m in results.items():
            contracts.save_run_record({
                "run_id": f"{args.run_id}-{split}", "workstream": "WS8", "split": split, "protocol": "C",
                "history_len": cfg["history_len"], "seed": args.seed,
                "metrics": {"NDCG@10": m["NDCG@10_long_view"], "HR@10": None, "Recall@400": None, "MRR": None,
                            **{k: v for k, v in m.items() if k != "NDCG@10_long_view"}, "p95_ms": None},
                "config_sha256": config_hash(cfg), "artifact_dir": f"v3/feedback/{args.run_id}",
                "frozen": split == "test", "arch": cfg["arch"], "train_period": cfg["train_period"],
                "note": "KuaiRand-Pure random-exposure logs; NDCG@10 uses long_view as relevance. "
                        "Not comparable with MicroLens rows."})
    if args.publish:
        target = contracts.publish(out, "WS8", args.publish,
                                   note="KuaiRand multi-task ranker (protocol C) with predictions; see "
                                        "reports/v3/ws8-feedback.md")
        print(f"published {target}")
    print(json.dumps({"run_dir": str(out), "metrics": results}, indent=1))
    return 0
