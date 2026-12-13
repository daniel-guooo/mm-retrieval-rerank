"""Fit and apply the pre-ranker; cross-fitted over the five user folds."""
from __future__ import annotations

from time import perf_counter
from typing import Sequence

import numpy as np
import torch

from mmrr.v3.prerank.data import PoolArrays
from mmrr.v3.prerank.model import PreRanker, listwise_loss


def tensors(data: PoolArrays, index: np.ndarray, teacher: np.ndarray | None = None):
    cand = data.candidates[index]
    mask = cand >= 0
    safe = np.where(mask, cand, 0)
    items = torch.from_numpy(data.item_emb[safe])
    log_freq = torch.from_numpy(np.where(mask, data.log_freq[safe], 0.0).astype(np.float32))
    out = {"short": torch.from_numpy(data.short[index]), "items": items,
           "ranks": torch.from_numpy(data.ranks[index]), "log_freq": log_freq, "mask": torch.from_numpy(mask)}
    if teacher is not None:
        out["teacher"] = torch.from_numpy(np.asarray(teacher[index], dtype=np.float32))
    return out


def score_arrays(model: PreRanker, data: PoolArrays, batch_size: int = 256) -> np.ndarray:
    """(n, P) pre-rank scores aligned with ``data.candidates`` (-inf on padding)."""
    model.eval()
    out = np.full(data.candidates.shape, -np.inf, dtype=np.float32)
    with torch.inference_mode():
        for lo in range(0, len(data), batch_size):
            index = np.arange(lo, min(lo + batch_size, len(data)))
            t = tensors(data, index)
            out[index] = model(t["short"], t["items"], t["ranks"], t["log_freq"], t["mask"]).numpy()
    return out


def recall_at(scores: np.ndarray, target_index: np.ndarray, ks: Sequence[int]) -> dict:
    """Share of requests whose target is among the top-k scores (absent targets count as misses)."""
    out = {}
    present = target_index >= 0
    rank = np.full(len(scores), np.iinfo(np.int64).max)
    if present.any():
        rows = np.flatnonzero(present)
        own = scores[rows, target_index[rows]]
        rank[rows] = 1 + (scores[rows] > own[:, None]).sum(axis=1)
    for k in ks:
        out[f"@{k}"] = float(np.mean(rank <= k))
    return out


def fit(train: Sequence[PoolArrays], cfg: dict, val: PoolArrays | None = None, teacher=None,
        log=print) -> tuple[PreRanker, list[dict]]:
    """Train on the requests whose target is in the pool (target CE, optional listwise KL to ``teacher``)."""
    torch.manual_seed(cfg["seed"])
    rng = np.random.default_rng(cfg["seed"])
    parts = []
    for p, data in enumerate(train):
        idx = np.flatnonzero(data.target_index >= 0)
        parts.extend((p, i) for i in idx)
    parts = np.array(parts, dtype=np.int64).reshape(-1, 2)
    if cfg["max_train_queries"] and len(parts) > cfg["max_train_queries"]:
        parts = parts[np.sort(rng.choice(len(parts), cfg["max_train_queries"], replace=False))]
    dim, n_routes = train[0].item_emb.shape[1], train[0].ranks.shape[1]
    model = PreRanker(dim, n_routes, cfg["hidden"], cfg["layers"], cfg["dot_scale"])
    optimizer = torch.optim.AdamW(model.parameters(), lr=cfg["lr"], weight_decay=cfg["weight_decay"])
    history = []
    for epoch in range(cfg["epochs"]):
        model.train()
        order = rng.permutation(len(parts))
        total, count, start = 0.0, 0, perf_counter()
        for lo in range(0, len(order), cfg["batch_size"]):
            batch = parts[order[lo:lo + cfg["batch_size"]]]
            losses = []
            for p in np.unique(batch[:, 0]):
                index = batch[batch[:, 0] == p, 1]
                t = tensors(train[p], index, None if teacher is None else teacher[p])
                logits = model(t["short"], t["items"], t["ranks"], t["log_freq"], t["mask"])
                target = torch.from_numpy(train[p].target_index[index])
                losses.append(listwise_loss(logits, target, t.get("teacher"), cfg["ce_weight"], cfg["kl_weight"],
                                            cfg["teacher_temperature"]) * len(index))
            loss = sum(losses) / len(batch)
            optimizer.zero_grad(set_to_none=True)
            loss.backward()
            torch.nn.utils.clip_grad_norm_(model.parameters(), 5.0)
            optimizer.step()
            total += float(loss.detach()) * len(batch)
            count += len(batch)
        entry = {"epoch": epoch + 1, "loss": total / max(count, 1), "n_queries": int(count),
                 "seconds": perf_counter() - start, "dot_scale": float(model.log_scale.detach().exp())}
        if val is not None:
            entry["val_recall"] = recall_at(score_arrays(model, val), val.target_index, (50, 100, 200))
        history.append(entry)
        log(f"prerank epoch {epoch + 1}: {entry}")
    return model, history


def top_k(scores: np.ndarray, item_ids: np.ndarray, k: int) -> tuple[list[list[int]], list[list[float]]]:
    """Per request: the k best item ids (score desc, item id asc) and their scores."""
    items, values = [], []
    for row_scores, row_ids in zip(scores, item_ids):
        valid = np.flatnonzero(np.isfinite(row_scores) & (row_ids >= 0))
        order = valid[np.lexsort((row_ids[valid], -row_scores[valid]))][:k]
        items.append(row_ids[order].tolist())
        values.append([round(float(v), 6) for v in row_scores[order]])
    return items, values
