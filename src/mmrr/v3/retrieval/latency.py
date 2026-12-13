"""Single-request CPU latency (design doc 9.2): one thread, 200 validation users, 15 warm-up requests."""
from __future__ import annotations

import random
from contextlib import contextmanager
from time import perf_counter

import numpy as np


@contextmanager
def single_thread():
    import torch
    from threadpoolctl import threadpool_limits

    previous = torch.get_num_threads()
    torch.set_num_threads(1)
    try:
        with threadpool_limits(limits=1):
            yield
    finally:
        torch.set_num_threads(previous)


def summarize(values_s) -> dict:
    ms = np.asarray(values_s, dtype=float) * 1000
    return {"p50_ms": float(np.percentile(ms, 50)), "p95_ms": float(np.percentile(ms, 95)),
            "mean_ms": float(ms.mean()), "n": int(len(ms))}


def sample_histories(histories, n_users: int = 200, warmup: int = 15, seed: int = 2025):
    rng = random.Random(seed)
    picked = rng.sample(range(len(histories)), min(n_users + warmup, len(histories)))
    return [histories[i] for i in picked], warmup


def bench_retriever(retriever, histories, n_users: int = 200, warmup: int = 15, seed: int = 2025) -> dict:
    """Per-route and total (routes + merge, user-model encoding reported separately) per request."""
    sample, warmup = sample_histories(histories, n_users, warmup, seed)
    per: dict[str, list[float]] = {}
    totals, with_encode = [], []
    with single_thread():
        for i, history in enumerate(sample):
            timings: dict = {}
            retriever.retrieve([history], timings)
            if i < warmup:
                continue
            for name, values in timings.items():
                per.setdefault(name, []).append(sum(values))
            totals.append(sum(sum(v) for k, v in timings.items() if k != "encode"))
            with_encode.append(sum(sum(v) for v in timings.values()))
    out = {name: summarize(values) for name, values in per.items()}
    out["retrieval_total"] = summarize(totals)
    out["retrieval_total_with_encode"] = summarize(with_encode)
    return out


def bench_v2_three_route(histories, n_users: int = 200, warmup: int = 15, seed: int = 2025, k: int = 400) -> dict:
    """Frozen V2 three-route retrieval (CLIP content + covisit + transition, RRF, Top-400) on history-5 inputs."""
    import os
    from pathlib import Path

    from mmrr.artifacts import load_json
    from mmrr.data.loaders import read_interactions
    from mmrr.data.schema import Sequence
    from mmrr.retrieval_v2 import CandidateSearch
    from mmrr.tower import TowerCatalog

    cache = Path(os.environ.get("MMRR_OUTPUT_ROOT", "outputs")) / "emb" / "clip-vit-b32" / "microlens"
    shared = Path(os.environ.get("MMRR_SHARED_ROOT", "/mnt/project-files/v3"))
    config = load_json(shared / "seed_outputs" / "v2_frozen_models" / "towers" / "full" / "checkpoint"
                       / "two_tower.json")["config"]
    catalog = TowerCatalog.load("microlens", cache)
    training = dict(read_interactions("microlens", "train"))
    search = CandidateSearch(catalog, training, None, "v2-hybrid", config["retrieval"])
    sample, warmup = sample_histories(histories, n_users, warmup, seed)
    times = []
    with single_thread():
        for i, history in enumerate(sample):
            seq = Sequence("bench", list(history)[-5:], -1)
            start = perf_counter()
            next(search.records([seq], k))
            if i >= warmup:
                times.append(perf_counter() - start)
    return {"v2_three_route_top400": summarize(times)}
