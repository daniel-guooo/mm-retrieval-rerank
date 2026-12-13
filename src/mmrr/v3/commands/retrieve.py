"""v3-retrieve: six-route retrieval + quota merge for validation and (5-fold cross-fitted) training pools."""
from __future__ import annotations

import json
from pathlib import Path

NAME = "v3-retrieve"
HELP = "WS5 candidate pools: validation candidates.jsonl and cross-fitted training folds"


def add_arguments(p):
    p.add_argument("--run-id", required=True, help="e.g. ws5-pool-v1-s2025")
    p.add_argument("--splits", default="val,train", help="comma list of val, train")
    p.add_argument("--folds", default="0,1,2,3,4", help="training folds to generate (one process per fold works)")
    p.add_argument("--user-model", help="user model dir (default: config user_model.artifact under the shared store)")
    p.add_argument("--user-model-kind", choices=("ws4", "v2_tower"), help="override config user_model.kind")
    p.add_argument("--tower-path", help="V2 tower dir with full/ and fold{k}/ (two_tower ablation route)")
    p.add_argument("--set", action="append", default=[], help="config override key.sub=json, e.g. quotas.cf=100")
    p.add_argument("--batch-size", type=int, default=256)
    p.add_argument("--max-queries", type=int, help="development: first N queries per split / fold")
    p.add_argument("--threads", type=int, default=4)
    p.add_argument("--no-loo", action="store_true", help="skip leave-one-route-out re-merges on validation")
    p.add_argument("--bench", type=int, default=0, help="single-thread latency on N validation users (15 warm-up)")
    p.add_argument("--bench-v2", action="store_true", help="also time frozen V2 three-route retrieval")
    p.add_argument("--finalize", action="store_true", help="write meta.json from finished parts")
    p.add_argument("--publish", help="publish the run dir as artifacts/ws5/<name> (after all parts exist)")
    p.add_argument("--record", action="store_true", help="write reports/v3/runs/<run_id>.json (validation)")


def run(args):
    import torch

    from mmrr.artifacts import save_json
    from mmrr.v3 import contracts, paths
    from mmrr.v3.retrieval import settings
    from mmrr.v3.retrieval.run import (load_assets, read_queries, run_train_fold, run_val, user_model_path,
                                       write_meta)

    torch.set_num_threads(args.threads)
    cfg = settings.load()
    cfg = settings.apply_overrides(cfg, args.set)
    if args.user_model_kind:
        cfg["user_model"]["kind"] = args.user_model_kind
    cfg = settings.check(cfg)
    model_path = user_model_path(cfg, args.user_model)
    out_dir = paths.stage_dir("retrieval", args.run_id)
    out_dir.mkdir(parents=True, exist_ok=True)
    pinned = out_dir / "run_config.json"
    if pinned.exists():
        if json.loads(pinned.read_text(encoding="utf-8")) != cfg:
            raise ValueError(f"{pinned} holds another config; use a new run id")
    else:
        save_json(pinned, cfg)
    pool_version = args.run_id
    splits = [s for s in args.splits.split(",") if s]
    if "val" in splits:
        assets = load_assets(cfg, None, model_path, tower_path=args.tower_path)
        info = run_val(cfg, assets, out_dir, pool_version, args.batch_size, args.max_queries,
                       leave_one_out=not args.no_loo)
        print(json.dumps({k: info[k] for k in ("n_rows", "pool_size", "pool_recall", "seq_recall",
                                               "seq_recall_matched_pool_size")}, indent=2))
        if args.bench:
            from mmrr.v3.retrieval.latency import bench_retriever, bench_v2_three_route
            from mmrr.v3.retrieval.retriever import Retriever

            histories = read_queries("val")["history"].tolist()
            latency = bench_retriever(Retriever(assets, cfg), histories, args.bench)
            if args.bench_v2:
                latency.update(bench_v2_three_route(histories, args.bench))
            save_json(out_dir / "val" / "latency.json", latency)
            print(json.dumps(latency, indent=2))
    if "train" in splits:
        from mmrr.v3.data.queries import fold_assignment
        from mmrr.v3.retrieval.assets import train_sequences

        sequences = train_sequences()
        assignment = fold_assignment([u for u, _ in sequences], 5, 2025)
        queries = read_queries("train")
        check = dict(zip(queries["user"], queries["fold"]))
        if any(assignment[u] != f for u, f in check.items()):
            raise ValueError("fold assignment differs from queries/train.parquet")
        for fold in [int(f) for f in args.folds.split(",") if f]:
            assets = load_assets(cfg, fold, model_path, sequences, assignment, args.tower_path)
            info = run_train_fold(cfg, assets, fold, out_dir, args.batch_size, args.max_queries)
            print(json.dumps({k: info[k] for k in ("fold", "n_queries", "n_kept", "pool_recall")}))
    if args.finalize or args.publish:
        parts = {}
        for fold in range(5):
            part = out_dir / "train" / f"fold{fold}.json"
            if part.exists():
                parts[f"fold{fold}"] = json.loads(part.read_text(encoding="utf-8"))
        val_metrics = out_dir / "val" / "metrics.json"
        extra = {"train_folds": parts,
                 "val": json.loads(val_metrics.read_text(encoding="utf-8")) if val_metrics.exists() else None}
        write_meta(out_dir, cfg, args.run_id, pool_version, model_path, extra)
    if args.record:
        record_run(args.run_id, cfg, out_dir)
    if args.publish:
        missing = [f"fold{k}" for k in range(5) if not (out_dir / "train" / f"fold{k}.npz").exists()]
        if missing or not (out_dir / "val" / "candidates.jsonl").exists():
            raise FileNotFoundError(f"cannot publish {out_dir}: missing {missing or 'val'}")
        target = contracts.publish(out_dir, "WS5", args.publish,
                                   note=f"WS5 candidate pool {args.run_id}: val candidates.jsonl + train fold npz")
        print(f"published {target}")


def record_run(run_id: str, cfg: dict, out_dir: Path) -> None:
    from mmrr.v3 import contracts, paths
    from mmrr.v3.config import config_hash

    metrics = json.loads((out_dir / "val" / "metrics.json").read_text(encoding="utf-8"))
    latency_path = out_dir / "val" / "latency.json"
    latency = json.loads(latency_path.read_text(encoding="utf-8")) if latency_path.exists() else {}
    flat = {"pool_recall": metrics["pool_recall"], "pool_size": metrics["pool_size"]["mean"],
            "seq_Recall@650": metrics["seq_recall"]["@650"],
            "Recall@100": metrics["pool_recall_rrf_order"]["@100"],
            "Recall@400": metrics["pool_recall_rrf_order"]["@400"],
            "lowfreq_pool_recall": metrics["by_target_freq"].get("1-10", {}).get("pool_recall"),
            "p95_ms": latency.get("retrieval_total", {}).get("p95_ms")}
    contracts.save_run_record({
        "run_id": run_id, "workstream": "WS5", "split": "val", "protocol": "A", "history_len": 50,
        "seed": 2025, "metrics": flat, "config_sha256": config_hash(cfg),
        "artifact_dir": str(out_dir.relative_to(paths.OUTPUT_ROOT)), "routes": metrics["routes"],
    })
