"""Candidate pool storage.

- Validation (and later test) pools: ``<split>/candidates.jsonl``, one ``contracts.candidate_row`` per
  request (``route_scores`` / ``route_ranks`` keyed by route, ``None`` where a route did not recall the item).
- Training pools (5-fold cross-fitted, ~250k requests) are too large as JSON (~50 KB a row), so each fold is
  one compressed ``train/fold{k}.npz`` holding only requests whose target is in the pool, plus
  ``train/summary_fold{k}.parquet`` with every request (target rank or null, pool size, per-route hit).
  ``iter_train_rows`` turns the arrays back into contract rows; ``load_train_fold`` gives the arrays.

npz arrays (n rows, P = widest pool, R routes in ``meta.json["routes"]`` order):
``query_id`` (n,) str, ``user`` (n,) str, ``target`` (n,) int64, ``target_rank`` (n,) int16 (1-based),
``n_candidates`` (n,) int16, ``candidates`` (n, P) int32 (-1 pad, RRF order), ``scores`` (n, P) float32 (RRF),
``route_ranks`` (n, R, P) uint16 (0 = not recalled), ``route_scores`` (n, R, P) float16 (NaN = not recalled).
Histories are not repeated here: join ``queries/train.parquet`` on ``query_id``.
"""
from __future__ import annotations

import json
from pathlib import Path
from typing import Iterator, Sequence

import numpy as np

from mmrr.v3 import contracts
from mmrr.v3.retrieval.base import CandidatePool


def pool_row(query_id: str, user: str, history, target, pool: CandidatePool, pool_version: str) -> dict:
    return contracts.candidate_row(query_id, user, history, target, pool.items, pool.scores, pool_version,
                                   route_scores={k: [None if v is None else round(float(v), 5) for v in vals]
                                                 for k, vals in pool.route_scores.items()},
                                   route_ranks=pool.route_ranks)


class TrainFoldWriter:
    def __init__(self, routes: Sequence[str]):
        self.routes = list(routes)
        self.chunks: list[dict] = []
        self.summary: list[dict] = []

    def add(self, query_ids, users, targets, pools: Sequence[CandidatePool], fold: int) -> None:
        keep = []
        for qid, user, target, pool in zip(query_ids, users, targets, pools):
            rank = pool.rank_of(target)
            hit = {}
            for r in self.routes:
                j = pool.route_names.index(r) if r in pool.route_names else None
                hit[f"hit_{r}"] = bool(rank is not None and j is not None and pool.rank_matrix[j, rank - 1] > 0)
            self.summary.append({"query_id": qid, "user": user, "fold": fold, "target": int(target),
                                 "target_rank": rank, "pool_size": len(pool), **hit})
            if rank is not None:
                keep.append((qid, user, int(target), rank, pool))
        if not keep:
            return
        width = max(len(p) for *_, p in keep)
        n, r = len(keep), len(self.routes)
        cands = np.full((n, width), -1, dtype=np.int32)
        scores = np.zeros((n, width), dtype=np.float32)
        ranks = np.zeros((n, r, width), dtype=np.uint16)
        rscores = np.full((n, r, width), np.nan, dtype=np.float16)
        for i, (*_, pool) in enumerate(keep):
            m = len(pool)
            cands[i, :m] = pool.item_array
            scores[i, :m] = pool.score_array
            for j, route in enumerate(self.routes):
                if route not in pool.route_names:
                    continue
                src = pool.route_names.index(route)
                ranks[i, j, :m] = np.minimum(pool.rank_matrix[src], np.iinfo(np.uint16).max)
                rscores[i, j, :m] = pool.score_matrix[src]
        self.chunks.append({"query_id": np.array([k[0] for k in keep]), "user": np.array([k[1] for k in keep]),
                            "target": np.array([k[2] for k in keep], dtype=np.int64),
                            "target_rank": np.array([k[3] for k in keep], dtype=np.int16),
                            "n_candidates": np.array([len(k[4]) for k in keep], dtype=np.int16),
                            "candidates": cands, "scores": scores, "route_ranks": ranks, "route_scores": rscores})

    def save(self, npz_path: Path, summary_path: Path) -> dict:
        import pandas as pd

        from mmrr.artifacts import atomic_path

        width = max((c["candidates"].shape[1] for c in self.chunks), default=0)

        def pad(a, value):
            extra = width - a.shape[-1]
            if extra <= 0:
                return a
            widths = [(0, 0)] * (a.ndim - 1) + [(0, extra)]
            return np.pad(a, widths, constant_values=value)

        arrays = {}
        for key, value in (("candidates", -1), ("scores", 0), ("route_ranks", 0), ("route_scores", np.nan)):
            arrays[key] = np.concatenate([pad(c[key], value) for c in self.chunks]) if self.chunks else \
                np.zeros((0, len(self.routes), 0) if key.startswith("route") else (0, 0))
        for key in ("query_id", "user", "target", "target_rank", "n_candidates"):
            arrays[key] = np.concatenate([c[key] for c in self.chunks]) if self.chunks else np.zeros(0)
        npz_path.parent.mkdir(parents=True, exist_ok=True)
        with atomic_path(npz_path) as temp:
            with open(temp, "wb") as stream:
                np.savez_compressed(stream, **arrays)
        with atomic_path(summary_path) as temp:
            pd.DataFrame(self.summary).to_parquet(temp, index=False)
        return {"n_queries": len(self.summary), "n_kept": int(len(arrays["target"])), "width": int(width)}


def load_train_fold(directory: Path, fold: int) -> dict:
    with np.load(Path(directory) / "train" / f"fold{fold}.npz", allow_pickle=False) as data:
        return {k: data[k] for k in data.files}


def iter_train_rows(directory: Path, fold: int, histories: dict | None = None,
                    pool_version: str | None = None) -> Iterator[dict]:
    """Contract rows from a training fold; ``histories`` maps query_id -> history (else [])."""
    meta = json.loads((Path(directory) / "meta.json").read_text(encoding="utf-8"))
    routes = meta["routes"]
    version = pool_version or meta["pool_version"]
    arrays = load_train_fold(directory, fold)
    for i in range(len(arrays["target"])):
        m = int(arrays["n_candidates"][i])
        ranks = arrays["route_ranks"][i, :, :m]
        scores = arrays["route_scores"][i, :, :m].astype(np.float32)
        qid = str(arrays["query_id"][i])
        row = contracts.candidate_row(
            qid, str(arrays["user"][i]), (histories or {}).get(qid, []), int(arrays["target"][i]),
            arrays["candidates"][i, :m].tolist(), arrays["scores"][i, :m].tolist(), version,
            route_scores={r: [None if not np.isfinite(v) else float(v) for v in scores[j]]
                          for j, r in enumerate(routes)},
            route_ranks={r: [None if v == 0 else int(v) for v in ranks[j]] for j, r in enumerate(routes)})
        yield row
