"""v3-prerank pipeline: load pools, fit full + cross-fitted models, write top-k and metrics."""
from __future__ import annotations

import json
from pathlib import Path
from time import perf_counter

import numpy as np
import torch

from mmrr.artifacts import atomic_path, save_json, sha256
from mmrr.v3 import contracts, paths
from mmrr.v3.config import load_config, sidecar
from mmrr.v3.prerank.data import PoolArrays, from_candidate_rows, from_train_fold, read_candidate_file
from mmrr.v3.prerank.model import PreRanker
from mmrr.v3.prerank.train import fit, recall_at, score_arrays, top_k

SCHEMA = {"keep": int, "distill_from": str, "hidden": int, "layers": int, "dot_scale": float, "epochs": int,
          "batch_size": int, "lr": float, "weight_decay": float, "max_train_queries": int, "ce_weight": float,
          "kl_weight": float, "teacher_temperature": float, "seed": int}
CONFIG_PATH = paths.CONFIG_DIR / "prerank.json"


def load_settings(overrides=None) -> dict:
    cfg = load_config(CONFIG_PATH, SCHEMA, overrides)
    if cfg["distill_from"] not in ("none", "user_model", "ranker"):
        raise ValueError("prerank.distill_from must be none, user_model or ranker")
    return cfg


def save_model(model: PreRanker, path: Path, cfg: dict, routes: list[str], fold, history) -> None:
    with atomic_path(path) as temp:
        torch.save({"state": model.state_dict(), "dim": model.dim, "n_routes": model.n_routes, "routes": routes,
                    "hidden": cfg["hidden"], "layers": cfg["layers"], "fold": fold, "history": history}, temp)


def load_model(path: Path) -> tuple[PreRanker, dict]:
    blob = torch.load(path, map_location="cpu", weights_only=False)
    model = PreRanker(blob["dim"], blob["n_routes"], blob["hidden"], blob["layers"])
    model.load_state_dict(blob["state"])
    return model.eval(), blob


def teacher_scores(data: PoolArrays, kind: str) -> np.ndarray | None:
    if kind == "none":
        return None
    if kind == "user_model":
        cand = np.where(data.candidates >= 0, data.candidates, 0)
        scores = np.einsum("nd,npd->np", data.short, data.item_emb[cand])
        return np.where(data.candidates >= 0, scores, -np.inf).astype(np.float32)
    raise NotImplementedError("ranker teacher scores arrive with WS6 (ranker_v1 on the training pools)")


def ordering_metrics(data: PoolArrays, scores: np.ndarray, ks=(10, 50, 100, 200)) -> dict:
    rrf = -np.where(data.candidates >= 0, np.arange(data.candidates.shape[1])[None, :], np.inf)
    dot = np.where(data.candidates >= 0,
                   np.einsum("nd,npd->np", data.short, data.item_emb[np.where(data.candidates >= 0,
                                                                              data.candidates, 0)]), -np.inf)
    pool_recall = float(np.mean(data.target_index >= 0))
    pre = recall_at(scores, data.target_index, ks)
    return {"pool_recall": pool_recall, "prerank": pre, "rrf_order": recall_at(rrf, data.target_index, ks),
            "user_model_order": recall_at(dot, data.target_index, ks),
            "retention@200": (pre["@200"] / pool_recall) if pool_recall else None}


def bench(model: PreRanker, data: PoolArrays, n_users: int = 200, warmup: int = 15, seed: int = 2025) -> dict:
    from mmrr.v3.prerank.train import tensors
    from mmrr.v3.retrieval.latency import single_thread, summarize

    rng = np.random.default_rng(seed)
    index = rng.choice(len(data), min(n_users + warmup, len(data)), replace=False)
    times = []
    with single_thread(), torch.inference_mode():
        for i, row in enumerate(index):
            start = perf_counter()
            t = tensors(data, np.array([row]))
            scores = model(t["short"], t["items"], t["ranks"], t["log_freq"], t["mask"]).numpy()[0]
            np.argpartition(-scores, min(199, len(scores) - 1))
            if i >= warmup:
                times.append(perf_counter() - start)
    return summarize(times)
