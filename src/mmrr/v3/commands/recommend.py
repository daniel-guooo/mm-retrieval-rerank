"""v3-recommend: one request through the V3 serving chain (design doc 9.4).

    python scripts/pipeline.py v3-recommend --history 3176 16351 17865 17698 --k 10
"""
from __future__ import annotations

import json
import logging
from pathlib import Path

from mmrr.v3 import paths

NAME = "v3-recommend"
HELP = "serve one V3 recommendation (always k items, with fallbacks and stage timings)"


def add_arguments(p):
    p.add_argument("--config", type=Path, default=paths.CONFIG_DIR / "serve.json")
    p.add_argument("--history", type=int, nargs="*", default=[], help="raw item ids, oldest first")
    p.add_argument("--k", type=int, default=10)
    p.add_argument("--request-id", default="")
    p.add_argument("--repeat", type=int, default=1, help="serve the request this many times (timings of the last)")


def run(args):
    from mmrr.v3.serve import Recommender

    logging.basicConfig(level=logging.WARNING, format="%(levelname)s %(name)s: %(message)s")
    recommender = Recommender.from_config(args.config)
    for _ in range(max(1, args.repeat)):
        slate = recommender.recommend(list(args.history), args.k, request_id=args.request_id)
    print(json.dumps({"request_id": args.request_id, "history": list(args.history), "items": slate.items,
                      "reasons": slate.reasons, "sources": slate.sources,
                      "scores": [round(s, 6) for s in slate.scores], "ranker_ranks": slate.ranker_ranks,
                      "fallback_level": slate.fallback_level, "fallbacks": slate.fallbacks,
                      "model_versions": slate.model_versions,
                      "timing_ms": {k: round(v, 3) for k, v in slate.timing_ms.items()}}, indent=2))
