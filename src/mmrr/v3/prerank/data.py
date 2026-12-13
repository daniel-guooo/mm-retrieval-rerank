"""Pre-ranker inputs: candidate pools as arrays plus fold-matched user-model vectors.

Training users of fold k use the fold-k user model (short vectors and item embeddings) and
``train_freq_fold{k}``; validation uses the full versions, exactly as the pools were built.
"""
from __future__ import annotations

import json
from dataclasses import dataclass
from pathlib import Path

import numpy as np

from mmrr.v3 import contracts


@dataclass
class PoolArrays:
    query_id: np.ndarray            # (n,) str
    target: np.ndarray              # (n,) int64
    candidates: np.ndarray          # (n, P) int64 catalog positions, -1 = padding
    item_ids: np.ndarray            # (n, P) int64 item ids, -1 = padding
    ranks: np.ndarray               # (n, R, P) int32, 0 = route did not recall
    target_index: np.ndarray        # (n,) int64 position of the target in the pool, -1 = absent
    short: np.ndarray               # (n, d) float32
    fold: int | None
    item_emb: np.ndarray            # (N, d) float32
    log_freq: np.ndarray            # (N,) float32
    routes: list[str]
    route_scores: np.ndarray | None = None   # (n, R, P) float32, NaN = not recalled (optional)

    def __len__(self) -> int:
        return len(self.query_id)

    def subset(self, index) -> "PoolArrays":
        index = np.asarray(index)
        return PoolArrays(self.query_id[index], self.target[index], self.candidates[index], self.item_ids[index],
                          self.ranks[index], self.target_index[index], self.short[index], self.fold,
                          self.item_emb, self.log_freq, self.routes,
                          None if self.route_scores is None else self.route_scores[index])


def positions_of(item_ids: np.ndarray, catalog: np.ndarray) -> np.ndarray:
    pos = np.searchsorted(catalog, item_ids)
    pos = np.clip(pos, 0, len(catalog) - 1)
    ok = (item_ids >= 0) & (catalog[pos] == item_ids)
    return np.where(ok, pos, -1)


def encode_short(backend, histories, batch_size: int = 2048) -> np.ndarray:
    out = []
    for lo in range(0, len(histories), batch_size):
        out.append(np.asarray(backend.encode(histories[lo:lo + batch_size]).short, dtype=np.float32))
    return np.concatenate(out) if out else np.zeros((0, backend.item_embeddings().shape[1]), np.float32)


def from_train_fold(pool_dir: Path, fold: int, backend, train_freq: np.ndarray, histories: dict,
                    with_route_scores: bool = False) -> PoolArrays:
    from mmrr.v3.retrieval.pool import load_train_fold

    meta = json.loads((Path(pool_dir) / "meta.json").read_text(encoding="utf-8"))
    arrays = load_train_fold(pool_dir, fold)
    catalog = np.asarray(backend.item_ids)
    ids = arrays["candidates"].astype(np.int64)
    qids = arrays["query_id"].astype(str)
    short = encode_short(backend, [histories[q] for q in qids])
    ranks = np.minimum(arrays["route_ranks"], np.iinfo(np.int16).max).astype(np.int16)
    return PoolArrays(qids, arrays["target"].astype(np.int64), positions_of(ids, catalog).astype(np.int32),
                      ids.astype(np.int32), ranks, arrays["target_rank"].astype(np.int64) - 1,
                      short, fold, np.asarray(backend.item_embeddings(), dtype=np.float32),
                      np.log1p(train_freq.astype(np.float32)), list(meta["routes"]),
                      arrays["route_scores"].astype(np.float32) if with_route_scores else None)


def from_candidate_rows(rows, routes: list[str], backend, train_freq: np.ndarray,
                        fold: int | None = None) -> PoolArrays:
    rows = list(rows)
    width = max((len(r["candidates"]) for r in rows), default=0)
    n, n_routes = len(rows), len(routes)
    ids = np.full((n, width), -1, dtype=np.int64)
    ranks = np.zeros((n, n_routes, width), dtype=np.int16)
    target_index = np.full(n, -1, dtype=np.int64)
    for i, row in enumerate(rows):
        m = len(row["candidates"])
        ids[i, :m] = row["candidates"]
        for j, route in enumerate(routes):
            values = (row.get("route_ranks") or {}).get(route)
            if values is not None:
                ranks[i, j, :m] = [0 if v is None else min(v, 32767) for v in values]
        if row.get("target_rank"):
            target_index[i] = row["target_rank"] - 1
    catalog = np.asarray(backend.item_ids)
    short = encode_short(backend, [r["history"] for r in rows])
    return PoolArrays(np.array([r["query_id"] for r in rows]),
                      np.array([-1 if r["target"] is None else r["target"] for r in rows], dtype=np.int64),
                      positions_of(ids, catalog), ids, ranks, target_index, short, fold,
                      np.asarray(backend.item_embeddings(), dtype=np.float32),
                      np.log1p(train_freq.astype(np.float32)), list(routes))


def read_candidate_file(path: Path):
    return list(contracts.read_rows(path, contracts.validate_candidate_row))
