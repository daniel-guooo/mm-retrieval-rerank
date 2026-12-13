"""v3-prerank: fit the distilled pre-ranker on a WS5 pool and keep the top 200 per request."""
from __future__ import annotations

import json
from pathlib import Path

NAME = "v3-prerank"
HELP = "WS5 pre-ranker: fit (full + 5 cross-fitted folds) and write per-request top-200"


def add_arguments(p):
    p.add_argument("--run-id", required=True, help="e.g. ws5-prerank-v1-s2025")
    p.add_argument("--pool", required=True, help="v3-retrieve run dir or published artifacts/ws5/<pool>")
    p.add_argument("--user-model", help="user model dir the pool was built with (default from retrieval config)")
    p.add_argument("--user-model-kind", choices=("ws4", "v2_tower"))
    p.add_argument("--set", action="append", default=[], help="prerank config override key=json")
    p.add_argument("--no-cross-fit", action="store_true", help="skip the five fold models (validation only)")
    p.add_argument("--threads", type=int, default=4)
    p.add_argument("--bench", type=int, default=200, help="single-thread latency users (0 = skip)")
    p.add_argument("--publish", help="publish the run dir as artifacts/ws5/<name>")
    p.add_argument("--record", action="store_true")
    p.add_argument("--teacher", help="WS6 artifact dir with teacher/train/fold{k}_scores.npz (distill_from=ranker)")
    p.add_argument("--ranker-val", help="WS6 artifact dir with teacher/val/scores.npz: ranker top-10 retention "
                                        "(default: --teacher)")
    p.add_argument("--evaluate", help="existing v3-prerank run dir or artifacts/ws5/prerank_*: skip training, "
                                      "score validation with its model_full.pt and report ranker retention")


def run(args):
    import numpy as np
    import torch

    from mmrr.artifacts import atomic_path, save_json, sha256
    from mmrr.v3 import contracts, paths
    from mmrr.v3.config import config_hash, sidecar
    from mmrr.v3.prerank import run as pr
    from mmrr.v3.prerank.data import from_candidate_rows, from_train_fold, read_candidate_file
    from mmrr.v3.prerank.train import fit, score_arrays, top_k
    from mmrr.v3.retrieval import settings
    from mmrr.v3.retrieval.assets import load_item_features
    from mmrr.v3.retrieval.backends import load_user_backend
    from mmrr.v3.retrieval.run import read_queries, user_model_path

    torch.set_num_threads(args.threads)
    overrides = {}
    for pair in args.set:
        key, _, value = pair.partition("=")
        overrides[key] = json.loads(value)
    cfg = pr.load_settings(overrides)
    rcfg = settings.load()
    if args.user_model_kind:
        rcfg["user_model"]["kind"] = args.user_model_kind
    model_path = user_model_path(rcfg, args.user_model)
    pool_dir = Path(args.pool).expanduser()
    pool_meta = json.loads((pool_dir / "meta.json").read_text(encoding="utf-8"))
    routes = pool_meta["routes"]
    out = paths.stage_dir("prerank", args.run_id)
    out.mkdir(parents=True, exist_ok=True)

    def backend_for(fold):
        items = load_item_features(fold, rcfg["item_vectors"], rcfg["semantic_ids"])
        return load_user_backend(rcfg["user_model"]["kind"], model_path, fold, items.codes[:, 0],
                                 rcfg["multi_interests"]), items.train_freq

    backend, freq = backend_for(None)
    val = from_candidate_rows(read_candidate_file(pool_dir / "val" / "candidates.jsonl"), routes, backend, freq)
    ranker_dir = Path(args.ranker_val or args.teacher or "").expanduser() if (args.ranker_val or args.teacher) else None
    ranker_val = ranker_dir / "teacher" / "val" / "scores.npz" if ranker_dir else None
    if ranker_val is not None and not ranker_val.exists():
        print(f"no {ranker_val}: ranker retention skipped", flush=True)
        ranker_val = None
    if args.evaluate:
        model, _ = pr.load_model(Path(args.evaluate).expanduser() / "model_full.pt")
        scores = score_arrays(model, val)
        metrics = {"evaluated": str(args.evaluate), "val": pr.ordering_metrics(val, scores)}
        if ranker_val is not None:
            metrics["ranker"] = pr.ranker_metrics(val, scores, pr.load_teacher(ranker_val, val), cfg["keep"])
        save_json(out / "metrics.json", metrics)
        print(json.dumps(metrics, indent=2))
        return
    queries = read_queries("train")
    histories = dict(zip(queries["query_id"], queries["history"]))
    folds = []
    for k in range(5):
        b, f = backend_for(k)
        folds.append(from_train_fold(pool_dir, k, b, f, histories))
        print(f"fold {k}: {len(folds[-1])} training requests with the target in the pool", flush=True)
    teacher_dir = Path(args.teacher).expanduser() if args.teacher else None
    teachers = [pr.teacher_scores(d, cfg["distill_from"],
                                  teacher_dir / "teacher" / "train" / f"fold{k}_scores.npz" if teacher_dir else None)
                for k, d in enumerate(folds)]
    teachers = None if all(t is None for t in teachers) else teachers

    model, history = fit(folds, cfg, val, teachers)
    pr.save_model(model, out / "model_full.pt", cfg, routes, None, history)
    scores = score_arrays(model, val)
    metrics = {"val": pr.ordering_metrics(val, scores), "history_full": history}
    if ranker_val is not None:
        metrics["ranker"] = pr.ranker_metrics(val, scores, pr.load_teacher(ranker_val, val), cfg["keep"])
    items, values = top_k(scores, val.item_ids, cfg["keep"])
    rows = [{"query_id": str(q), "candidates": c, "scores": s} for q, c, s in zip(val.query_id, items, values)]
    (out / "val").mkdir(exist_ok=True)
    contracts.write_rows(out / "val" / "scores.jsonl", rows, contracts.validate_score_row)
    ranks = [{"query_id": r["query_id"], "target": int(t), "rank": (r["candidates"].index(int(t)) + 1
                                                                    if int(t) in r["candidates"] else None)}
             for r, t in zip(rows, val.target)]
    contracts.write_rows(out / "val" / "ranks.jsonl", ranks, contracts.validate_rank_row)
    if args.bench:
        metrics["latency"] = pr.bench(model, val, args.bench)
    if not args.no_cross_fit:
        (out / "train").mkdir(exist_ok=True)
        metrics["cross_fit"] = {}
        for k in range(5):
            target = out / "train" / f"fold{k}_scores.npz"
            if target.exists():
                continue
            others = [folds[j] for j in range(5) if j != k]
            teach = None if teachers is None else [teachers[j] for j in range(5) if j != k]
            m_k, h_k = fit(others, cfg, None, teach)
            pr.save_model(m_k, out / f"model_fold{k}.pt", cfg, routes, k, h_k)
            s_k = score_arrays(m_k, folds[k])
            metrics["cross_fit"][f"fold{k}"] = {"history": h_k, **pr.ordering_metrics(folds[k], s_k)}
            with atomic_path(target) as temp:
                with open(temp, "wb") as stream:
                    np.savez_compressed(stream, query_id=folds[k].query_id,
                                        scores=np.where(np.isfinite(s_k), s_k, np.nan).astype(np.float16))
    save_json(out / "metrics.json", metrics)
    save_json(out / "meta.json", {**contracts.provenance(), "run_id": args.run_id, **sidecar(cfg),
                                  "pool": pool_dir.name, "pool_version": pool_meta.get("pool_version"),
                                  "routes": routes, "user_model": {"kind": rcfg["user_model"]["kind"],
                                                                   "path_name": model_path.name},
                                  "files": {"val/scores.jsonl": "top-k per validation request (validate_score_row)",
                                            "train/fold{k}_scores.npz": "cross-fitted scores aligned with the "
                                                                        "pool's train/fold{k}.npz candidates"},
                                  "sha256": {p.name: sha256(p) for p in sorted(out.glob("*.pt"))}})
    print(json.dumps(metrics["val"], indent=2))
    if args.record:
        v = metrics["val"]
        contracts.save_run_record({
            "run_id": args.run_id, "workstream": "WS5", "split": "val", "protocol": "A", "history_len": 50,
            "seed": cfg["seed"], "config_sha256": config_hash(cfg),
            "artifact_dir": str(out.relative_to(paths.OUTPUT_ROOT)),
            "metrics": {"Recall@100": v["prerank"]["@100"], "Recall@200": v["prerank"]["@200"],
                        "pool_recall": v["pool_recall"], "retention@200": v["retention@200"],
                        "ranker_hit_retention": metrics.get("ranker", {}).get("prerank", {}).get("hit_retention"),
                        "p95_ms": metrics.get("latency", {}).get("p95_ms")}})
    if args.publish:
        target = contracts.publish(out, "WS5", args.publish, note=f"WS5 pre-ranker {args.run_id} on {pool_dir.name}")
        print(f"published {target}")
