"""Item-side tables and dense candidate features for the WS6 ranker (design doc 8.1).

Fold rule (design doc 13.2): features of fold-k training queries use fold-k item vectors,
semantic IDs, train frequencies and behaviour statistics; validation and test use the full ones.

Aligned vectors of different folds come from separately trained aligners, so their coordinate
systems differ (mean cosine between an item's fold and full vector is ~0). Similarities inside one
space are unaffected, but a vector used as a model *input* must live in one shared space: the fold
tables are rotated onto the full table with an orthogonal Procrustes map (a 128 x 128 rotation
fitted over items, carrying no per-user information). Semantic-ID code numbers are likewise not
comparable across folds, so codes enter only through match counts, never as embeddings.
"""
from __future__ import annotations

import numpy as np

from mmrr.v3.ranker.settings import MISSING_RANK, V2, Layout

PAD, UNKNOWN, ROW_OFFSET = 0, 1, 2
HISTORY_DECAY = 0.8
FREQ_EDGES = (1, 11, 101)  # buckets 0 / 1-10 / 11-100 / >100 (design doc 11.1)


def procrustes(source: np.ndarray, target: np.ndarray) -> np.ndarray:
    """Orthogonal R minimising ||source @ R - target||."""
    u, _, vt = np.linalg.svd(source.T.astype(np.float64) @ target.astype(np.float64))
    return (u @ vt).astype(np.float32)


def _pad(table: np.ndarray, fill=0) -> np.ndarray:
    head = np.full((ROW_OFFSET, *table.shape[1:]), fill, dtype=table.dtype)
    return np.concatenate([head, table])


class ItemSide:
    """One fold's item tables in model-row order (row 0 = PAD, 1 = UNKNOWN, item i -> index + 2)."""

    def __init__(self, item_ids, aligned, codes, category, freq, bow, fold: int | None,
                 rotation: np.ndarray | None = None, clip: tuple[np.ndarray, np.ndarray] | None = None):
        self.item_ids = np.asarray(item_ids, dtype=np.int64)
        self.fold = fold
        self.lookup = {int(item): i + ROW_OFFSET for i, item in enumerate(self.item_ids.tolist())}
        aligned = np.asarray(aligned, dtype=np.float32)
        self.aligned = _pad(aligned)                                   # this fold's own space
        self.aligned_input = _pad(aligned @ rotation if rotation is not None else aligned)  # shared space
        self.codes = _pad(np.asarray(codes, dtype=np.int64), -1)
        self.category = _pad(np.asarray(category, dtype=np.int64), -1)
        self.freq = _pad(np.asarray(freq, dtype=np.int64), 0)
        from scipy import sparse

        bow = sparse.csr_matrix(bow, dtype=np.float32)
        self.bow = sparse.vstack([sparse.csr_matrix((ROW_OFFSET, bow.shape[1]), dtype=np.float32), bow]).tocsr()
        self.tag_count = np.asarray(self.bow.sum(axis=1)).ravel()
        # raw CLIP title / cover vectors (no behaviour, identical for every fold); zeros when absent
        self.clip = None if clip is None else tuple(_pad(np.asarray(v, dtype=np.float32)) for v in clip)

    @classmethod
    def from_store(cls, store, fold: int | None, vectors: str = "aligned_v1", semantic_ids: str = "aligned_v1"):
        aligned = store.vectors(vectors, fold)
        rotation = procrustes(aligned, store.vectors(vectors, None)) if fold is not None else None
        bow = store.hashtag_bow()
        bow.data[:] = 1.0
        return cls(store.item_ids, aligned, store.semantic_ids(semantic_ids, fold),
                   store.table["category_id"].to_numpy(), store.train_freq(fold), bow, fold, rotation,
                   clip=getattr(store, "clip_vectors", load_clip)(store.item_ids))

    @property
    def n_rows(self) -> int:
        return len(self.item_ids) + ROW_OFFSET

    def rows(self, items) -> np.ndarray:
        """Raw item ids -> model rows; -1 (padding) -> PAD, unknown ids -> UNKNOWN."""
        items = np.asarray(items, dtype=np.int64)
        flat = items.ravel()
        out = np.fromiter((PAD if i < 0 else self.lookup.get(int(i), UNKNOWN) for i in flat),
                          dtype=np.int64, count=len(flat))
        return out.reshape(items.shape)


def load_clip(item_ids: np.ndarray, cache=None) -> tuple[np.ndarray, np.ndarray] | None:
    """CLIP ViT-B/32 title and cover vectors from the V2 cache, aligned with ``item_ids``."""
    from mmrr.v3 import paths

    cache = cache or paths.clip_cache_dir()
    if not (cache / "item_ids.npy").is_file():
        return None
    ids = np.load(cache / "item_ids.npy")
    if not np.array_equal(ids, item_ids):
        raise ValueError("CLIP cache item ids differ from the item store")
    text = np.load(cache / "item_text.npy").astype(np.float32)
    cover = np.load(cache / "item_img.npy").astype(np.float32) * np.load(cache / "item_has_img.npy")[:, None]
    return text, cover


def pack_histories(histories, length: int) -> np.ndarray:
    """Right-aligned (oldest -> newest, newest in the last column) raw ids, padded with -1."""
    out = np.full((len(histories), length), -1, dtype=np.int64)
    for i, history in enumerate(histories):
        history = list(history)[-length:]
        if history:
            out[i, length - len(history):] = history
    return out


def freq_bucket(freq: np.ndarray) -> np.ndarray:
    return np.searchsorted(np.asarray(FREQ_EDGES), freq, side="right").astype(np.float32)


class ContentUserModel:
    """Stand-in for the WS4 user model until it is published: a recency-weighted mean of the
    fold's aligned vectors scored against the catalog (same 2 signals the user model provides)."""

    name = "content"

    def __init__(self, side: ItemSide):
        self.side = side

    def signals(self, history_rows: np.ndarray, cand_rows: np.ndarray, state=None):
        """(B, N) catalog scores and (B, C) best-interest scores (None: no interest head); ``state`` unused."""
        vectors = self.side.aligned
        mask = history_rows > UNKNOWN
        age = (history_rows.shape[1] - 1 - np.arange(history_rows.shape[1]))[None, :]
        weights = np.where(mask, HISTORY_DECAY ** age, 0.0).astype(np.float32)
        user = np.einsum("bl,bld->bd", weights, vectors[history_rows])
        user /= np.maximum(np.linalg.norm(user, axis=1, keepdims=True), 1e-12)
        scores = user @ vectors[ROW_OFFSET:].T                     # (B, N)
        return scores, None


DEFAULT_POOL_RRF = {"constant": 60.0, "weights": {}}   # WS5 pool_v1: equal-weight RRF over the six routes


def rrf_scores(route_ranks: dict, n: int, spec: dict | None = None) -> np.ndarray:
    """Pool score of each of ``n`` candidates as weighted RRF of its route ranks (1-based; None/0 = miss):
    sum_r w_r / (constant + rank_r). The ranker recomputes it with the weights of the pool it was trained on,
    so a serving merge with other weights does not shift the feature."""
    spec = spec or DEFAULT_POOL_RRF
    out = np.zeros(n, dtype=np.float64)
    for route, ranks in (route_ranks or {}).items():
        r = np.asarray([0 if v is None else v for v in list(ranks)[:n]], dtype=np.float64)
        w = float((spec.get("weights") or {}).get(route, 1.0))
        out[:len(r)] += np.where(r > 0, w / (float(spec["constant"]) + np.maximum(r, 1)), 0.0)
    return out


def route_names(routes) -> list[str]:
    return ["pool_score", "pool_rank_log", "routes_hit", "best_rank_log",
            *[f"{route}_{part}" for route in routes for part in ("rank_log", "score", "hit")]]


def route_columns(scores, ranks, route_scores, positions) -> np.ndarray:
    """(B, C, 4 + 3R) from arrays: scores (B, C) pool score, ranks / route_scores (B, R, C) with
    rank 0 = not retrieved, positions (B, C) 0-based position in the pool. Columns as ``route_names``."""
    B, R, C = ranks.shape
    out = np.zeros((B, C, 4 + 3 * R), dtype=np.float32)
    out[:, :, 0] = scores * 100.0
    out[:, :, 1] = np.log1p(positions + 1.0)
    hit = ranks > 0
    rank = np.where(hit, ranks, MISSING_RANK).astype(np.float32)
    out[:, :, 4::3] = np.log1p(rank).transpose(0, 2, 1)
    out[:, :, 5::3] = np.where(hit, np.nan_to_num(route_scores.astype(np.float32)), 0.0).transpose(0, 2, 1)
    out[:, :, 6::3] = hit.transpose(0, 2, 1)
    out[:, :, 2] = hit.sum(axis=1)
    out[:, :, 3] = np.log1p(rank.min(axis=1)) if R else np.log1p(MISSING_RANK)
    return out


def route_block(rows, picks, routes=V2.routes) -> np.ndarray:
    """Route columns (``route_names``) from candidate-row dicts; picks[b] = indices into row b's candidates.
    Missing routes count as not retrieved."""
    B, C, R = len(rows), len(picks[0]), len(routes)
    scores = np.zeros((B, C), dtype=np.float32)
    ranks = np.zeros((B, R, C), dtype=np.float32)
    rscores = np.zeros((B, R, C), dtype=np.float32)
    positions = np.zeros((B, C), dtype=np.float32)
    for b, (row, pick) in enumerate(zip(rows, picks)):
        pick = np.asarray(pick)
        n = len(row["candidates"])
        scores[b] = np.asarray(row.get("scores") or [0.0] * n, dtype=np.float32)[pick]
        positions[b] = pick
        for r, route in enumerate(routes):
            rr = (row.get("route_ranks") or {}).get(route) or [None] * n
            rs = (row.get("route_scores") or {}).get(route) or [None] * n
            ranks[b, r] = [0 if rr[j] is None else rr[j] for j in pick]
            rscores[b, r] = [0.0 if rs[j] is None else rs[j] for j in pick]
    return route_columns(scores, ranks, rscores, positions)


def candidate_features(side: ItemSide, behavior, user_model, history_rows: np.ndarray,
                       cand_rows: np.ndarray, routes: np.ndarray, full_history_len: np.ndarray,
                       layout: Layout = V2, user_state=None) -> np.ndarray:
    """Dense (B, C, F) features in ``layout.features`` order.

    history_rows (B, L) right-aligned model rows (PAD = 0); cand_rows (B, C) model rows;
    routes (B, C, 11) from ``route_block``; behavior = the fold's V2 BehaviorIndex (or None);
    user_state: an already-encoded user-model state for these B requests (serving), else encoded here.
    """
    B, C = cand_rows.shape
    out = np.zeros((B, C, len(layout.features)), dtype=np.float32)
    f = layout.index
    for i, name in enumerate(route_names(layout.routes)):
        if name in f:
            out[:, :, f[name]] = routes[:, :, i]
    mask = history_rows > UNKNOWN
    n_hist = np.maximum(mask.sum(axis=1), 1)

    # user-model signals: logit, catalog rank percentile, best interest
    scores, interests = (user_model.signals(history_rows, cand_rows) if user_state is None
                         else user_model.signals(history_rows, cand_rows, state=user_state))
    seen = history_rows[mask] - ROW_OFFSET
    seen_b = np.nonzero(mask)[0]
    scores[seen_b, seen] = -np.inf
    cand_index = np.clip(cand_rows - ROW_OFFSET, 0, scores.shape[1] - 1)
    logits = np.take_along_axis(scores, cand_index, axis=1)
    order = -np.sort(scores, axis=1)[:, ::-1]                     # ascending negated scores
    for b in range(B):
        out[b, :, f["um_rank_pct"]] = np.searchsorted(order[b], -logits[b], side="left") / scores.shape[1]
    out[:, :, f["um_logit"]] = np.where(np.isfinite(logits), logits, -1.0)
    if interests is not None:
        out[:, :, f["um_interest_max"]] = interests
    out[:, :, f["history_len_log"]] = np.log1p(full_history_len)[:, None]

    freq = side.freq[cand_rows]
    out[:, :, f["freq_log"]] = np.log1p(freq)
    out[:, :, f["freq_bucket"]] = freq_bucket(freq)

    # content match against the history
    sims = np.einsum("bcd,bld->bcl", side.aligned[cand_rows], side.aligned[history_rows])
    out[:, :, f["aligned_max"]] = np.where(mask[:, None, :], sims, -np.inf).max(axis=2)
    out[:, :, f["aligned_last"]] = sims[:, :, -1]
    out[:, :, f["aligned_mean"]] = (sims * mask[:, None, :]).sum(axis=2) / n_hist[:, None]
    cc, hc = side.codes[cand_rows], side.codes[history_rows]
    level = mask[:, None, :]
    for depth, name in enumerate(("sid_l1", "sid_l12", "sid_l123")):
        level = level & (cc[:, :, None, depth] == hc[:, None, :, depth])
        out[:, :, f[name]] = np.log1p(level.sum(axis=2))
    same = (side.category[cand_rows][:, :, None] == side.category[history_rows][:, None, :]) & mask[:, None, :]
    out[:, :, f["category_frac"]] = same.sum(axis=2) / n_hist[:, None]
    out[:, :, f["hashtag_jaccard"]] = hashtag_jaccard(side, history_rows, cand_rows)
    if side.clip is not None:
        for name, table in zip(("clip_text", "clip_cover"), side.clip):
            sims = np.einsum("bcd,bld->bcl", table[cand_rows], table[history_rows])
            out[:, :, f[f"{name}_max"]] = np.where(mask[:, None, :], sims, -1.0).max(axis=2)
            out[:, :, f[f"{name}_last"]] = sims[:, :, -1]
    if behavior is not None:
        out[:, :, f["last_transition"]] = last_transition(side, behavior, history_rows[:, -1], cand_rows)
    if not np.isfinite(out).all():
        raise ValueError("non-finite ranker feature")
    return out


def hashtag_jaccard(side: ItemSide, history_rows, cand_rows) -> np.ndarray:
    from scipy import sparse

    B, C = cand_rows.shape
    L = history_rows.shape[1]
    flat = history_rows.ravel()
    pick = sparse.csr_matrix(((flat > UNKNOWN).astype(np.float32), flat, np.arange(0, B * L + 1, L)),
                             shape=(B, side.n_rows))
    pick.eliminate_zeros()
    union = (pick @ side.bow).tocsr()
    union.data[:] = 1.0
    union_size = np.asarray(union.sum(axis=1)).ravel()
    cand = side.bow[cand_rows.ravel()]
    inter = np.asarray(cand.multiply(union[np.repeat(np.arange(B), C)]).sum(axis=1)).reshape(B, C)
    size = side.tag_count[cand_rows]
    denom = size + union_size[:, None] - inter
    return np.where(denom > 0, inter / np.maximum(denom, 1e-9), 0.0).astype(np.float32)


def last_transition(side: ItemSide, behavior, last_rows, cand_rows) -> np.ndarray:
    """V2 'last_transition': normalised ordered-transition weight from the newest history item."""
    out = np.zeros(cand_rows.shape, dtype=np.float32)
    ids = side.item_ids
    norms = behavior.normalizers
    for b, last in enumerate(last_rows):
        if last <= UNKNOWN:
            continue
        source = int(ids[last - ROW_OFFSET])
        outgoing = behavior.edges["transition"].get(source)
        if not outgoing:
            continue
        for c, row in enumerate(cand_rows[b]):
            if row <= UNKNOWN:
                continue
            item = int(ids[row - ROW_OFFSET])
            weight = outgoing.get(item)
            if weight:
                out[b, c] = weight / (norms[source] * norms[item])
    return out
