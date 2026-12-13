"""v3-retrieval-e2e: end-to-end HR@10 of quota settings through the pre-ranker and a WS6 ranker."""
from __future__ import annotations

import json

NAME = "v3-retrieval-e2e"
HELP = "WS5 quota check on validation: retrieve -> merge -> pre-rank top 200 -> ranker, HR@10 per setting"


def add_arguments(p):
    p.add_argument("--run-id", required=True)
    p.add_argument("--settings", required=True, help="JSON list of quota dicts (the first is the reference)")
    p.add_argument("--prerank", required=True, help="model_full.pt of a v3-prerank run or artifact")
    p.add_argument("--ranker", required=True, help='Scorer spec JSON, e.g. {"factory": '
                                                   '"mmrr.v3.ranker.scoring:factory", "path": "shared:artifacts/ws6/ranker_v1"}')
    p.add_argument("--rrf-weights", help="JSON route weights for the merge order (default: retrieval config); "
                                         "use {} for rankers trained on equal-weight RRF pools such as pool_v1")
    p.add_argument("--user-model")
    p.add_argument("--max-queries", type=int)
    p.add_argument("--threads", type=int, default=4)


def run(args):
    import torch

    from mmrr.artifacts import save_json
    from mmrr.v3 import paths
    from mmrr.v3.retrieval import settings
    from mmrr.v3.retrieval.e2e import end_to_end
    from mmrr.v3.retrieval.run import user_model_path

    torch.set_num_threads(args.threads)
    cfg = settings.load()
    results = end_to_end(cfg, json.loads(args.settings), user_model_path(cfg, args.user_model), args.prerank,
                         json.loads(args.ranker), None if args.rrf_weights is None else json.loads(args.rrf_weights),
                         args.max_queries)
    out = paths.stage_dir("retrieval", args.run_id)
    out.mkdir(parents=True, exist_ok=True)
    save_json(out / "e2e.json", {"ranker": json.loads(args.ranker), "prerank": args.prerank, "results": results})
    print(json.dumps(results, indent=2))
