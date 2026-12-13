"""Quality checks for item vectors and semantic ids (WS3 acceptance, design doc 5.2, 13.6).

- Single-route kNN retrieval over the full catalog: score every item against the history
  (``last`` item, history ``mean``, or V2's ``max_last`` = 0.75 max + 0.25 last similarity),
  exclude history items, ties broken by item id ascending; one 1-based rank per query
  (None when the target is in the history), Recall@K over all queries.
- Recall by target training frequency bucket (cold items).
- Level-1 semantic id vs hashtag agreement: share-a-tag rate for same-code pairs vs random pairs.
"""
from __future__ import annotations

from typing import Sequence

import numpy as np

QUERY_MODES = ("last", "mean", "max_last")
FREQ_BUCKETS = (("0", 0, 0), ("1-10", 1, 10), ("11-100", 11, 100), (">100", 101, None))


def target_ranks(vectors: np.ndarray, item_ids: np.ndarray, histories: Sequence[Sequence[int]],
                 targets: Sequence[int], mode: str, batch: int = 256) -> list[int | None]:
    if mode not in QUERY_MODES:
        raise ValueError(f"mode must be one of {QUERY_MODES}")
    index = {int(item): row for row, item in enumerate(item_ids.tolist())}
    vectors = np.ascontiguousarray(vectors, dtype=np.float32)
    ranks: list[int | None] = []
    for start in range(0, len(targets), batch):
        hist_rows = [[index[int(i)] for i in h] for h in histories[start:start + batch]]
        tgt_rows = np.asarray([index[int(t)] for t in targets[start:start + batch]])
        lengths = np.asarray([len(h) for h in hist_rows])
        flat = np.asarray([r for h in hist_rows for r in h])
        last = np.cumsum(lengths) - 1
        if mode == "last":
            scores = vectors[flat[last]] @ vectors.T
        elif mode == "mean":
            starts = np.concatenate([[0], np.cumsum(lengths)[:-1]])
            q = np.add.reduceat(vectors[flat], starts, axis=0)
            q /= np.maximum(np.linalg.norm(q, axis=1, keepdims=True), 1e-12)
            scores = q @ vectors.T
        else:
            sims = vectors[flat] @ vectors.T
            starts = np.concatenate([[0], np.cumsum(lengths)[:-1]])
            scores = 0.75 * np.maximum.reduceat(sims, starts, axis=0) + 0.25 * sims[last]
        query_of = np.repeat(np.arange(len(hist_rows)), lengths)
        scores[query_of, flat] = -np.inf
        target_scores = scores[np.arange(len(tgt_rows)), tgt_rows]
        better = (scores > target_scores[:, None]).sum(axis=1)
        tied = ((scores == target_scores[:, None]) & (np.arange(scores.shape[1])[None, :] < tgt_rows[:, None])).sum(1)
        for value, b, t in zip(target_scores, better, tied):
            ranks.append(None if not np.isfinite(value) else int(b + t + 1))
    return ranks


def recall(ranks: Sequence[int | None], k: int) -> float:
    return float(np.mean([r is not None and r <= k for r in ranks])) if len(ranks) else 0.0


def bucket_of(freq: int) -> str:
    for name, low, high in FREQ_BUCKETS:
        if freq >= low and (high is None or freq <= high):
            return name
    raise ValueError(freq)


def recall_by_bucket(ranks, target_freq, ks) -> dict:
    groups: dict[str, list] = {name: [] for name, _, _ in FREQ_BUCKETS}
    for rank, freq in zip(ranks, target_freq):
        groups[bucket_of(int(freq))].append(rank)
    return {name: {"n": len(rs), **{f"Recall@{k}": recall(rs, k) for k in ks}} for name, rs in groups.items()}


def shared_tag_rate(bow, codes: np.ndarray) -> dict:
    """P(two items share an in-vocabulary tag | same code) vs | any two tagged items."""
    from scipy import sparse

    tags = sparse.csr_matrix(bow)[:, 1:]  # drop UNK
    tagged = np.asarray(tags.sum(axis=1)).ravel() > 0
    tags = (tags[tagged] > 0).astype(np.float32)
    codes = np.asarray(codes)[tagged]
    overlap = (tags @ tags.T).tocsr()
    overlap.setdiag(0)
    overlap.eliminate_zeros()
    n = tags.shape[0]
    random_rate = overlap.nnz / (n * (n - 1))
    coo = overlap.tocoo()
    same_sharing = int((codes[coo.row] == codes[coo.col]).sum())
    counts = np.bincount(codes)
    same_pairs = int((counts * (counts - 1)).sum())
    same_rate = same_sharing / same_pairs if same_pairs else 0.0
    return {"tagged_items": int(n), "same_code_share_rate": same_rate, "random_share_rate": random_rate,
            "lift": same_rate / random_rate if random_rate else None}


def primary_tag_nmi(bow, codes: np.ndarray) -> float:
    """NMI between the code and each tagged item's most common in-vocabulary tag."""
    from scipy import sparse
    from sklearn.metrics import normalized_mutual_info_score

    tags = sparse.csr_matrix(bow)[:, 1:]
    popularity = np.asarray(tags.sum(axis=0)).ravel()
    labels, keep = [], []
    for row in range(tags.shape[0]):
        cols = tags.indices[tags.indptr[row]:tags.indptr[row + 1]]
        if len(cols):
            labels.append(int(cols[np.argmax(popularity[cols])]))
            keep.append(row)
    return float(normalized_mutual_info_score(labels, np.asarray(codes)[keep]))


def paired_recall_bootstrap(base: Sequence, variant: Sequence, k: int, samples: int = 2000,
                            seed: int = 2025) -> dict:
    a = np.asarray([r is not None and r <= k for r in base], dtype=float)
    b = np.asarray([r is not None and r <= k for r in variant], dtype=float)
    diff = b - a
    rng = np.random.default_rng(seed)
    boot = diff[rng.integers(0, len(diff), size=(samples, len(diff)))].mean(axis=1)
    low, high = np.quantile(boot, [0.025, 0.975])
    return {"metric": f"Recall@{k}", "baseline": float(a.mean()), "variant": float(b.mean()),
            "diff": float(diff.mean()), "ci_low": float(low), "ci_high": float(high)}


def label_agreement(codes: np.ndarray, labels: np.ndarray) -> dict:
    """NMI and purity of codes against item labels (e.g. the 100K category); label 0 = unknown, skipped."""
    from sklearn.metrics import normalized_mutual_info_score

    codes, labels = np.asarray(codes), np.asarray(labels)
    keep = labels > 0
    codes, labels = codes[keep], labels[keep]
    if not len(codes):
        return {"n": 0, "nmi": None, "purity": None}
    majority = 0
    for code in np.unique(codes):
        majority += np.bincount(labels[codes == code]).max()
    return {"n": int(len(codes)), "nmi": float(normalized_mutual_info_score(labels, codes)),
            "purity": float(majority / len(codes))}
