"""v3-slate: batch slates for a split, lambda sweep and rule ablations, run record and publishing.

    python scripts/pipeline.py v3-slate --sweep            # validation, WS5/WS6 inputs or V2 stand-ins
    python scripts/pipeline.py v3-slate --record --benchmark <v3-benchmark.json> --publish slate_v1
    python scripts/pipeline.py v3-slate --serve --sweep --record --publish slate_v2   # inputs from recommend()
"""
from __future__ import annotations

import json
from pathlib import Path

from mmrr.v3 import contracts, paths
from mmrr.v3.config import config_hash, load_config

NAME = "v3-slate"
HELP = "apply the V3 slate rules to a scored candidate pool for a whole split (slate.jsonl)"
STANDIN_FALLBACKS = ["user_model_unavailable", "v2_retrieval", "ranker_unavailable"]


def add_arguments(p):
    p.add_argument("--config", type=Path, default=paths.CONFIG_DIR / "slate.json")
    p.add_argument("--split", default="val", choices=("val", "test"))
    p.add_argument("--allow-test", action="store_true", help="WS9 only, after the V3 freeze")
    p.add_argument("--candidates", type=Path, help="candidate manifest (default: WS5 pool_v1, else V2 stand-in)")
    p.add_argument("--scores", type=Path, help="ranker scores aligned with it (default: WS6 ranker_v1, else V2 DIN)")
    p.add_argument("--serve", type=Path, nargs="?", const=paths.CONFIG_DIR / "serve.json",
                   help="build the inputs with recommend()'s stages up to the ranker (default configs/v3/serve.json)")
    p.add_argument("--queries", type=Path, help="V3 query table (default: <queries>/<split>.parquet)")
    p.add_argument("--run-id", help="default ws7-slate-<inputs>-s2025")
    p.add_argument("--output", type=Path, help="default $MMRR_OUTPUT_ROOT/v3/slate/<run-id>")
    p.add_argument("--sweep", action="store_true", help="lambda sweep + ablations (sweep.json); uses the chosen lambda")
    p.add_argument("--limit", type=int, help="first N queries only (smoke runs; no record)")
    p.add_argument("--history-len", type=int, help="history length of the pool's queries (stand-in: 5)")
    p.add_argument("--record", action="store_true", help="write reports/v3/runs/<run-id>.json")
    p.add_argument("--benchmark", type=Path, help="v3-benchmark JSON whose end-to-end P95 goes into the record")
    p.add_argument("--publish", help="publish the output directory as artifacts/ws7/<name>")
    p.add_argument("--seed", type=int, default=2025)


def standin_versions() -> dict:
    din = paths.shared_root() / "seed_outputs" / "v2_frozen_models" / "models" / "din-tower" / "interest_ranker.json"
    versions = {"retrieval": "v2-hybrid-400"}
    if din.is_file():
        versions["ranker"] = "v2-din:" + json.loads(din.read_text(encoding="utf-8"))["model_sha256"][:12]
    return versions


def run(args):
    from mmrr.v3.slate import batch
    from mmrr.v3.slate.items import SlateItems
    from mmrr.v3.slate.policy import SCHEMA, SlatePolicy, with_rules

    if args.split == "test" and not args.allow_test:
        raise PermissionError("test slates are produced once, by WS9, after the V3 freeze (--allow-test)")
    cfg = load_config(args.config, SCHEMA)
    query_table = args.queries or paths.queries_dir() / f"{args.split}.parquet"
    serve_cfg = None
    if args.serve:
        if args.candidates or args.scores:
            raise ValueError("--serve builds its own inputs; drop --candidates/--scores")
        from mmrr.v3.serve import Recommender

        recommender = Recommender.from_config(args.serve)
        serve_cfg = recommender.cfg
        queries, info = batch.serve_queries(recommender, query_table, args.split, args.limit)
        label = "serve"
        print(json.dumps({"fallbacks": info["fallbacks"], "stage_ms": info["stage_ms"]}, indent=2))
    elif args.candidates or args.scores:
        if not (args.candidates and args.scores):
            raise ValueError("give both --candidates and --scores")
        candidates, scores, label = args.candidates, args.scores, "custom"
    else:
        candidates, scores, label = batch.default_inputs(args.split)
    standin = label == "v2_frozen_standin"
    if not args.serve:
        queries, info = batch.load_queries(candidates, scores, query_table, args.split, args.limit)
    info["label"] = label
    items = SlateItems.published(vectors=cfg["vectors"], semantic_ids=cfg["semantic_ids"])
    extra_files = {}
    if args.sweep:
        result = batch.sweep(queries, items, cfg)
        extra_files["sweep.json"] = result
        cfg = with_rules(cfg, mmr_lambda=result["chosen_lambda"])
        print(f"chosen lambda = {result['chosen_lambda']}")
    if args.benchmark:
        extra_files["benchmark.json"] = json.loads(args.benchmark.read_text(encoding="utf-8"))
    policy = SlatePolicy(items, cfg)
    slates = batch.run(queries, policy)
    result = batch.evaluate(queries, slates, items, cfg)
    result["pool_recall"] = sum(q.target in set(q.pool.items) for q in queries) / max(len(queries), 1)
    if args.serve:
        result["retrieval_recall"] = info["retrieval_recall"]
    run_id = args.run_id or f"ws7-slate-{'v2standin' if standin else label}-s{args.seed}"
    output = args.output or paths.stage_dir("slate", run_id)
    extra = {"split": args.split, "seed": args.seed,
             "fallbacks": STANDIN_FALLBACKS if standin else [],
             "fallback_level": 2 if standin else 0,
             "model_versions": standin_versions() if standin else {}}
    meta = batch.export(output, queries, slates, policy, info, result, extra, extra_files)
    summary = {"output": str(output), "n_queries": meta["n_queries"], "config_sha256": meta["config_sha256"],
               "before": {k: result["before"][k] for k in ("HR@10", "NDCG@10", "ILD@10", "cluster_entropy@10",
                                                            "coverage@10", "lowfreq_share@10", "lowfreq_HR@10")},
               "after": {k: result["after"][k] for k in ("HR@10", "NDCG@10", "ILD@10", "cluster_entropy@10",
                                                          "coverage@10", "lowfreq_share@10", "lowfreq_HR@10")},
               "paired_NDCG@10": result["paired"]["NDCG@10"], "rules": result["rules"]}
    print(json.dumps(summary, indent=2))
    artifact = None
    if args.publish:
        artifact = contracts.publish(output, "WS7", args.publish,
                                     note=f"{args.split} slates, inputs {label}, slate config {meta['config_sha256'][:12]}")
        print(f"published {artifact}")
    if args.record:
        if args.limit:
            raise ValueError("--record needs the full split (drop --limit)")
        p95 = extra_files["benchmark.json"]["v3"]["end_to_end"]["p95_ms"] if args.benchmark else None
        after = result["after"]
        recall = ({"Recall@400": None, f"Recall@{round(info['retrieval_pool_size'])}": info["retrieval_recall"],
                   f"Recall@{serve_cfg['prerank_keep']}": result["pool_recall"]}
                  if args.serve else {"Recall@400": result["pool_recall"]})
        metrics = {**recall, "HR@10": after["HR@10"], "NDCG@10": after["NDCG@10"],
                   "MRR": after["MRR"], "HR@3": after["HR@3"], "NDCG@3": after["NDCG@3"], "HR@20": after["HR@20"],
                   "coverage@10": after["coverage@10"], "ILD@10": after["ILD@10"],
                   "lowfreq_HR@10": after["lowfreq_HR@10"], "cluster_entropy@10": after["cluster_entropy@10"],
                   "lowfreq_share@10": after["lowfreq_share@10"], "novelty@10": after["novelty@10"],
                   "exposure_gini@10": after["exposure_gini@10"], "p95_ms": p95,
                   **{f"before_{k}": result["before"][k] for k in ("HR@10", "NDCG@10", "coverage@10", "ILD@10",
                                                                    "cluster_entropy@10", "lowfreq_share@10",
                                                                    "lowfreq_HR@10")},
                   "ndcg_diff_ci_low": result["paired"]["NDCG@10"]["ci_low"],
                   "ndcg_diff_ci_high": result["paired"]["NDCG@10"]["ci_high"]}
        record = {"run_id": run_id, "workstream": "WS7", "split": args.split, "protocol": "A",
                  "history_len": args.history_len or (serve_cfg["history_len"] if serve_cfg else 5 if standin else 50), "seed": args.seed, "metrics": metrics,
                  "config_sha256": config_hash(cfg),
                  "artifact_dir": f"artifacts/ws7/{args.publish}" if args.publish else f"v3/slate/{run_id}",
                  "note": (f"slate rules on {label} inputs; lambda {cfg['mmr']['lambda']}, dispersal "
                           f"{'on' if cfg['dispersal']['enabled'] else 'off'}, explore "
                           f"{'on' if cfg['explore']['enabled'] else 'off'}")}
        print(f"run record {contracts.save_run_record(record)}")
