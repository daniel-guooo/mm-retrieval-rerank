"""v3-retrieval-tune: quota grid (<= 3 levels per route) on validation with a fixed pre-ranker."""
from __future__ import annotations

import json

NAME = "v3-retrieval-tune"
HELP = "WS5 quota tuning on validation: coordinate search scored by pre-rank Recall@200"

DEFAULT_GRID = {"seq": [200, 300, 400], "multi": [80, 160, 240], "cf": [100, 150, 200],
                "cluster": [25, 50, 100], "cold": [25, 50, 100], "explore": [10, 20, 40]}


def add_arguments(p):
    p.add_argument("--run-id", required=True)
    p.add_argument("--prerank-model", help="model_full.pt from v3-prerank (else pool recall only)")
    p.add_argument("--user-model")
    p.add_argument("--user-model-kind", choices=("ws4", "v2_tower"))
    p.add_argument("--grid", help="JSON {route: [levels]} (default: design levels)")
    p.add_argument("--objective", default="prerank_recall@200")
    p.add_argument("--max-queries", type=int)
    p.add_argument("--rounds", type=int, default=2)
    p.add_argument("--start", help="JSON quotas to start from (default: configs/v3/retrieval.json)")
    p.add_argument("--set", action="append", default=[], metavar="KEY=JSON", help="config override, repeatable")


def run(args):
    import numpy as np

    from mmrr.artifacts import save_json
    from mmrr.v3 import paths
    from mmrr.v3.prerank.data import encode_short
    from mmrr.v3.prerank.run import load_model
    from mmrr.v3.retrieval import settings
    from mmrr.v3.retrieval.retriever import Retriever
    from mmrr.v3.retrieval.run import load_assets, read_queries, route_names, user_model_path
    from mmrr.v3.retrieval.tune import coordinate_search

    cfg = settings.apply_overrides(settings.load(), args.set)
    if args.start:
        cfg["quotas"] = {**cfg["quotas"], **json.loads(args.start)}
    if args.user_model_kind:
        cfg["user_model"]["kind"] = args.user_model_kind
    grid = json.loads(args.grid) if args.grid else DEFAULT_GRID
    deep = {**cfg, "quotas": {r: max(grid.get(r, [q])) for r, q in cfg["quotas"].items()}}
    deep["quotas"]["seq"] = max(deep["quotas"]["seq"], 1000)       # deep enough for top-up and matched seq
    deep["multi_per_interest"] = max(cfg["multi_per_interest"],
                                     -(-deep["quotas"].get("multi", 0) // cfg["multi_interests"]))
    deep = settings.check(deep)
    model_path = user_model_path(cfg, args.user_model)
    assets = load_assets(deep, None, model_path)
    queries = read_queries("val")
    if args.max_queries:
        queries = queries.iloc[:args.max_queries]
    histories, targets = queries["history"].tolist(), queries["target"].tolist()
    retriever = Retriever(assets, deep)
    outputs = {}
    for lo in range(0, len(histories), 256):
        part = retriever.outputs(histories[lo:lo + 256])
        for name, values in part.items():
            outputs.setdefault(name, []).extend(values)
    model = load_model(args.prerank_model)[0] if args.prerank_model else None
    objective = args.objective if model is not None or not args.objective.startswith("prerank") else "gain_over_seq"
    short = encode_short(assets.backend, histories)
    best, trials = coordinate_search(outputs, grid, cfg["quotas"], cfg["budget"], targets, route_names(cfg), short,
                                     assets.backend, assets.items.train_freq, model, objective, args.rounds)
    out = paths.stage_dir("retrieval", args.run_id)
    out.mkdir(parents=True, exist_ok=True)
    save_json(out / "tune.json", {"grid": grid, "start": cfg["quotas"], "best": best, "objective": objective,
                                  "trials": trials})
    print(json.dumps({"best": best}, indent=2))
