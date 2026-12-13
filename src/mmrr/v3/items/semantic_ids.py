"""v3-semantic-ids: residual K-means (RQ-KMeans) codes over item vectors (design doc 5.3).

Level 1 clusters the vectors; each next level clusters the residual left by the previous
codeword. Output per item: ``levels`` codes in [0, codebook). Identical full codes are allowed
(they share embeddings downstream) and reported as the collision rate.

Codes built on behaviour-aligned vectors inherit their leakage scope, so every fold of the
aligned vectors gets its own codes (``semantic_ids/<name>/fold{k}/``).
"""
from __future__ import annotations

from pathlib import Path

import numpy as np

from mmrr.artifacts import sha256
from mmrr.v3 import contracts
from mmrr.v3.config import sidecar


def rq_kmeans(vectors: np.ndarray, levels: int, codebook: int, seed: int, n_init: int = 4):
    """Return codes (N, levels) int64, codebooks (levels, codebook, d) float32, per-level residual MSE."""
    from sklearn.cluster import KMeans

    residual = np.asarray(vectors, dtype=np.float64).copy()
    n = len(residual)
    k = min(codebook, n)
    codes = np.zeros((n, levels), dtype=np.int64)
    books = np.zeros((levels, codebook, residual.shape[1]), dtype=np.float32)
    errors = []
    for level in range(levels):
        km = KMeans(n_clusters=k, n_init=n_init, random_state=seed + level, max_iter=300)
        labels = km.fit_predict(residual)
        centers = km.cluster_centers_
        codes[:, level] = labels
        books[level, :k] = centers
        residual = residual - centers[labels]
        errors.append(float((residual ** 2).sum(axis=1).mean()))
    return codes, books, errors


def code_stats(codes: np.ndarray, codebook: int) -> dict:
    n, levels = codes.shape
    out = {"levels": {}}
    for level in range(levels):
        counts = np.bincount(codes[:, level], minlength=codebook)
        used = counts[counts > 0]
        p = used / used.sum()
        out["levels"][str(level + 1)] = {
            "utilization": float((counts > 0).mean()), "used_codes": int((counts > 0).sum()),
            "size_min": int(used.min()), "size_median": float(np.median(used)), "size_max": int(used.max()),
            "entropy_bits": float(-(p * np.log2(p)).sum()), "max_entropy_bits": float(np.log2(codebook))}
    for depth in range(1, levels + 1):
        _, inverse, counts = np.unique(codes[:, :depth], axis=0, return_inverse=True, return_counts=True)
        shared = counts[inverse.ravel()] > 1
        out[f"prefix{depth}"] = {"unique_codes": int(len(counts)), "collision_rate": float(shared.mean()),
                                 "max_items_per_code": int(counts.max())}
    out["collision_rate"] = out[f"prefix{levels}"]["collision_rate"]
    out["unique_full_codes"] = out[f"prefix{levels}"]["unique_codes"]
    return out


def build(vectors_dir: Path, output: Path, cfg: dict, name: str, fold: int | None, seed: int) -> dict:
    if (output / "meta.json").exists():
        meta = contracts.read_semantic_ids(output)[2]
        return {"fold": fold, "skipped": True, "collision_rate": meta["stats"]["collision_rate"]}
    item_ids, vectors, vmeta = contracts.read_vectors(vectors_dir)
    if vmeta.get("fold") != fold:
        raise contracts.ContractError(f"{vectors_dir}: fold {vmeta.get('fold')} != requested {fold}")
    levels, codebook = cfg["semantic_id_levels"], cfg["semantic_id_codebook"]
    codes, books, errors = rq_kmeans(vectors, levels, codebook, seed, cfg["semantic_id_n_init"])
    stats = code_stats(codes, codebook)
    stats["residual_mse"] = errors
    output.mkdir(parents=True, exist_ok=True)
    np.save(output / "codebooks.npy", books)
    meta = {"name": name, "source": f"RQ-KMeans over vectors/{vmeta['name']}", **sidecar(cfg),
            "seed": seed, "split": "train", "fold": fold, "codebook_size": codebook,
            "uses_behavior": bool(vmeta.get("uses_behavior")),
            "vectors_sha256": vmeta.get("sha256"), "codebooks_sha256": sha256(output / "codebooks.npy"),
            "stats": stats}
    contracts.write_semantic_ids(output, item_ids, codes, meta)
    return {"fold": fold, "skipped": False, "collision_rate": stats["collision_rate"],
            "utilization": [stats["levels"][str(i + 1)]["utilization"] for i in range(levels)]}
