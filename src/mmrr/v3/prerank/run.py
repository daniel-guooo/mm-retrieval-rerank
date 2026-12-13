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


def teacher_scores(data: PoolArrays, kind: str, teacher_file: Path | None = None) -> np.ndarray | None:
    """(n, P) teacher scores aligned with ``data`` (padding -inf): none, the user model's dot product, or WS6
    ranker scores from ``teacher_file`` (``teacher/{val/scores,train/fold{k}_scores}.npz``)."""
    if kind == "none":
        return None
    if kind == "user_model":
        cand = np.where(data.candidates >= 0, data.candidates, 0)
        scores = np.einsum("nd,npd->np", data.short, data.item_emb[cand])
        return np.where(data.candidates >= 0, scores, -np.inf).astype(np.float32)
    if teacher_file is None:
        raise ValueError("distill_from=ranker needs the WS6 teacher directory (--teacher)")
    return load_teacher(teacher_file, data)


def load_teacher(path: Path, data: PoolArrays) -> np.ndarray:
    """Rows matched by query_id, columns by pool position; if the file carries ``candidates`` they must equal
    the pool's. Requests the teacher did not score raise; padding and non-finite scores become -inf."""
    with np.load(path, allow_pickle=False) as blob:
        qids = blob["query_id"].astype(str)
        scores = blob["scores"].astype(np.float32)
        cands = blob["candidates"] if "candidates" in blob.files else None
    row = {q: i for i, q in enumerate(qids)}
    missing = [q for q in data.query_id if str(q) not in row]
    if missing:
        raise ValueError(f"{path}: no teacher scores for {len(missing)} requests, e.g. {missing[:3]}")
    index = np.array([row[str(q)] for q in data.query_id])
    width = data.item_ids.shape[1]
    out = np.full((len(data), width), -np.inf, dtype=np.float32)
    m = min(width, scores.shape[1])
    out[:, :m] = scores[index, :m]
    if cands is not None:
        theirs = np.full((len(data), width), -1, dtype=np.int64)
        theirs[:, :m] = cands[index, :m]
        if not np.array_equal(np.where(data.item_ids >= 0, data.item_ids, -1), theirs):
            raise ValueError(f"{path}: candidates differ from the pool's")
    out[(data.item_ids < 0) | ~np.isfinite(out)] = -np.inf
    return out


def ranker_metrics(data: PoolArrays, prerank: np.ndarray, ranker: np.ndarray, keep: int = 200, k: int = 10) -> dict:
    """How much of the ranker's top-k survives the pre-rank cut to ``keep`` (acceptance: >= 95%).

    ``hit_retention``: of the requests whose target is in the ranker's top-k over the whole pool, the share
    still in the ranker's top-k when it only sees the pre-rank top ``keep``. ``item_retention``: share of the
    ranker's top-k items (whole pool) inside the pre-rank top ``keep``. HR@k on the whole pool and after the
    cut, and the same for the user model's order as the cut."""
    valid = data.item_ids >= 0
    ranker = np.where(valid, ranker, -np.inf)

    def cut(order_scores):
        keep_idx = np.argsort(-np.where(valid, order_scores, -np.inf), axis=1, kind="stable")[:, :keep]
        mask = np.zeros_like(valid)
        np.put_along_axis(mask, keep_idx, True, axis=1)
        return mask & valid

    def top(scores, mask):
        masked = np.where(mask, scores, -np.inf)
        return np.argsort(-masked, axis=1, kind="stable")[:, :k]

    full_top = top(ranker, valid)
    t = data.target_index
    in_full = np.array([ti >= 0 and ti in row for ti, row in zip(t, full_top)])
    out = {"HR@k_full_pool": float(in_full.mean()), "k": k, "keep": keep}
    cand = np.where(valid, data.candidates, 0)
    dot = np.einsum("nd,npd->np", data.short, data.item_emb[cand])
    for name, order in (("prerank", prerank), ("user_model", dot)):
        mask = cut(order)
        cut_top = top(ranker, mask)
        in_cut = np.array([ti >= 0 and ti in row for ti, row in zip(t, cut_top)])
        kept_items = np.take_along_axis(mask, full_top, axis=1)
        out[name] = {"HR@k_after_cut": float(in_cut.mean()),
                     "hit_retention": float((in_full & in_cut).sum() / max(in_full.sum(), 1)),
                     "item_retention": float(kept_items[np.isfinite(np.take_along_axis(ranker, full_top, 1))].mean())}
    return out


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
