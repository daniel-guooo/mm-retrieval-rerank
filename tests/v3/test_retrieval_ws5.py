"""WS5 retrieval: quota merge, top-k ties, behaviour graph (V2 parity), routes, pools, fold safety."""
from collections import Counter

import numpy as np
import pytest

from mmrr.behavior import BehaviorIndex
from mmrr.v3 import contracts
from mmrr.v3.retrieval import settings
from mmrr.v3.retrieval.assets import FoldAssets, ItemFeatures, build_graph, hashtag_vectors
from mmrr.v3.retrieval.backends import UserState
from mmrr.v3.retrieval.base import FILL, merge, merge_one, top_items, top_positions, top_positions_batch
from mmrr.v3.retrieval.batch import RetrievalBatch
from mmrr.v3.retrieval.evaluate import RetrievalStats, freq_group
from mmrr.v3.retrieval.pool import TrainFoldWriter, iter_train_rows, load_train_fold, pool_row
from mmrr.v3.retrieval.retriever import Retriever
from mmrr.v3.retrieval.routes.cf import CFRoute
from mmrr.v3.retrieval.routes.cluster import ClusterRoute, allocate
from mmrr.v3.retrieval.routes.cold import ColdRoute
from mmrr.v3.retrieval.routes.explore import ExploreRoute
from mmrr.v3.retrieval.routes.multi import MultiRoute
from mmrr.v3.retrieval.routes.seq import SeqRoute

N, D = 60, 8
ITEM_IDS = np.arange(N) * 3 + 1          # sparse, ascending ids


class FakeBackend:
    """Mean-of-history user model over random item embeddings (same API as WS4 UserModel)."""

    def __init__(self, k=2, seed=0):
        rng = np.random.default_rng(seed)
        emb = rng.normal(size=(N, D)).astype(np.float32)
        self.emb = emb / np.linalg.norm(emb, axis=1, keepdims=True)
        self.item_ids = ITEM_IDS
        self.k = k
        self.lookup = {int(i): p for p, i in enumerate(ITEM_IDS)}

    def encode(self, histories):
        short = np.stack([self.emb[[self.lookup[i] for i in h]].mean(0) if h else np.zeros(D, np.float32)
                          for h in histories]).astype(np.float32)
        interests = np.stack([np.stack([self.emb[self.lookup[h[-1 - j % len(h)]]] if h else np.zeros(D)
                                        for j in range(self.k)]) for h in histories]).astype(np.float32)
        return UserState(short, interests, [list(h) for h in histories])

    def _mask(self, scores, histories):
        for row, h in enumerate(histories):
            for i in h:
                scores[row, ..., self.lookup[i]] = -np.inf
        return scores

    def score_all(self, state, exclude_history=True):
        return self._mask((state.short @ self.emb.T).astype(np.float32), state.histories)

    def score_interests(self, state, exclude_history=True):
        scores = np.einsum("bkd,nd->bkn", state.interests, self.emb).astype(np.float32)
        for row, h in enumerate(state.histories):
            for i in h:
                scores[row, :, self.lookup[i]] = -np.inf
        return scores

    def item_embeddings(self):
        return self.emb.copy()


SEQUENCES = [("u1", [1, 4, 7, 10, 13]), ("u2", [4, 7, 16, 19]), ("u3", [1, 7, 22, 25, 4]),
             ("u4", [28, 31, 34, 37]), ("u5", [10, 13, 16, 40, 43]), ("u6", [46, 49, 52, 1, 4])]


def make_assets(fold=None, assignment=None, seed=0):
    rng = np.random.default_rng(seed + 1)
    vectors = rng.normal(size=(N, D)).astype(np.float32)
    vectors /= np.linalg.norm(vectors, axis=1, keepdims=True)
    codes = np.stack([np.arange(N) % 6, np.arange(N) % 5, np.arange(N) % 7], axis=1)
    freq = np.array([(p * 7) % 25 for p in range(N)])
    items = ItemFeatures(ITEM_IDS, vectors, codes, freq, fold)
    graph = build_graph(ITEM_IDS, SEQUENCES, fold, assignment)
    return FoldAssets(fold, items, FakeBackend(), graph)


CFG = {
    "quotas": {"seq": 20, "multi": 8, "cf": 6, "cluster": 4, "cold": 4, "explore": 2},
    "multi_interests": 2, "multi_per_interest": 4, "multi_source": "auto", "prerank_keep": 10, "budget": 30, "rrf_constant": 60, "rrf_weights": {"seq": 2},
    "user_model": {"kind": "ws4", "artifact": "ws4/x"}, "item_vectors": "aligned_v1", "semantic_ids": "aligned_v1",
    "cf": {"recent": 5, "decay": 0.8, "weights": {"covisit": 1.0, "transition": 2.0}, "depth": 2.0},
    "cluster": {"level": 0, "seq_window": 20, "deficit_ratio": 0.5, "max_clusters": 3},
    "cold": {"max_freq": 10, "w_max": 0.75, "w_last": 0.25, "history": 50, "sources": {"aligned_v1": 1.0}},
    "explore": {"max_freq": 5, "level": 0},
}


# ---------------------------------------------------------------- top-k and merge

def test_top_positions_ties_and_inf():
    scores = np.array([0.5, 0.9, 0.5, -np.inf, 0.9, 0.1])
    assert top_positions(scores, 3).tolist() == [1, 4, 0]
    assert top_positions(scores, 10).tolist() == [1, 4, 0, 2, 5]
    assert top_positions(np.array([0.0, 0.3, -1.0]), 5, positive=True).tolist() == [1]
    assert top_items(scores, 2, labels=np.array([10, 20, 30, 40, 50, 60])) == [(20, 0.9), (50, 0.9)]
    rng = np.random.default_rng(0)
    batch = np.round(rng.normal(size=(20, 50)), 1)       # many ties
    batch[3, :10] = -np.inf
    for row, got in zip(batch, top_positions_batch(batch, 7)):
        assert got.tolist() == top_positions(row, 7).tolist()


def test_merge_quotas_dedup_fill_and_rrf_order():
    outputs = {
        "seq": [(1, 0.9), (2, 0.8), (3, 0.7), (4, 0.6), (5, 0.5), (6, 0.4), (7, 0.3)],
        "cf": [(3, 5.0), (8, 4.0), (9, 3.0), (10, 2.0)],
        "cold": [(9, 0.5), (11, 0.4)],
    }
    quotas = {"seq": 3, "cf": 3, "cold": 2}
    pool = merge_one(outputs, quotas, budget=8)
    assert sorted(pool.items) == [1, 2, 3, 4, 5, 8, 9, 11]          # 6 unique + 2 seq fill (4, 5)
    assert pool.counts == {"seq": 3, "cf": 2, "cold": 1, FILL: 2}
    ranks = dict(zip(pool.items, zip(pool.route_ranks["seq"], pool.route_ranks["cf"], pool.route_ranks["cold"])))
    assert ranks[3] == (3, 1, None)            # multi-route hit keeps both ranks
    assert ranks[9] == (None, 3, 1)
    assert ranks[4] == (4, None, None)         # fill keeps its seq rank
    assert ranks[10] if 10 in ranks else True  # cf rank 4 is beyond its quota, not pooled
    assert 10 not in pool.items
    primary = dict(zip(pool.items, pool.primary_sources))
    assert primary[3] == "seq" and primary[9] == "cf" and primary[4] == FILL
    sources = dict(zip(pool.items, pool.sources))
    assert sources[3] == ["seq", "cf"] and sources[9] == ["cf", "cold"] and sources[4] == ["seq"]
    sub = pool.subset([2, 0])
    assert sub.items == [pool.items[2], pool.items[0]] and sub.route_ranks["cf"] == [pool.route_ranks["cf"][2],
                                                                                     pool.route_ranks["cf"][0]]
    sub.scores = [2.0, 1.0]
    assert sub.scores == [2.0, 1.0]
    assert pool.scores == sorted(pool.scores, reverse=True)
    assert pool.items[0] == 3                  # two routes -> highest RRF
    row = pool_row("u__3", "u", [100], 9, pool, "v")
    contracts.validate_candidate_row(row)
    assert row["target_rank"] == pool.rank_of(9)


def test_merge_without_fill_and_batch_shapes():
    outputs = {"seq": [[(1, 1.0)], [(2, 1.0), (3, 0.5)]], "cf": [[(4, 1.0)], []]}
    pools = merge(outputs, {"seq": 1, "cf": 1}, budget=5)
    assert [p.items for p in pools] == [[1, 4], [2, 3]]
    assert pools[1].counts[FILL] == 1
    with pytest.raises(ValueError):
        merge({"seq": [[]], "cf": [[], []]}, {"seq": 1, "cf": 1}, 3)


# ---------------------------------------------------------------- behaviour graph

def test_behavior_graph_matches_v2_index():
    assets = make_assets()
    v2 = BehaviorIndex([items for _, items in SEQUENCES], set(ITEM_IDS.tolist()))
    for history in ([1, 4], [7, 13, 10], [46], [28, 31, 34, 37, 1, 4]):
        pos = assets.positions(history[-5:])      # V2 only excludes the items it was given
        for edge in ("covisit", "transition"):
            ours = assets.graph.retrieve([pos], edge, 50, recent=5, decay=0.8, labels=ITEM_IDS)[0]
            theirs = v2.retrieve(history[-5:], edge, 50)
            assert [i for i, _ in ours] == list(theirs)
            assert np.allclose([s for _, s in ours], list(theirs.values()), rtol=1e-5)


def test_fold_graph_excludes_fold_users():
    assignment = {"u1": 0, "u2": 1, "u3": 0, "u4": 2, "u5": 3, "u6": 4}
    full = make_assets()
    fold0 = make_assets(fold=0, assignment=assignment)
    assert fold0.graph.n_users == 4 and full.graph.n_users == 6
    # 22 and 25 only appear in u3 (fold 0): no edges in the fold-0 graph
    p22 = full.positions([22])[0]
    assert fold0.graph.freq[p22] == 0 and full.graph.freq[p22] == 1
    with pytest.raises(ValueError):
        build_graph(ITEM_IDS, SEQUENCES, 0, None)


# ---------------------------------------------------------------- routes

HISTORIES = [[1, 4, 7], [10, 13], [46, 49, 52, 1]]


def test_seq_multi_cf_exclude_history_and_respect_k():
    assets = make_assets()
    batch = RetrievalBatch(assets, HISTORIES)
    for route, k in ((SeqRoute(), 15), (MultiRoute(4), 8), (CFRoute(), 6)):
        out = route.retrieve(batch, k)
        assert len(out) == len(HISTORIES)
        for history, items in zip(HISTORIES, out):
            ids = [i for i, _ in items]
            assert len(ids) <= k and len(set(ids)) == len(ids)
            assert not set(ids) & set(history)
            assert [s for _, s in items] == sorted((s for _, s in items), reverse=True) or route.name == "multi"
    seq = SeqRoute().retrieve(batch, 15)[0]
    scores = assets.backend.score_all(assets.backend.encode([HISTORIES[0]]))[0]
    assert [i for i, _ in seq] == [int(ITEM_IDS[p]) for p in top_positions(scores, 15)]


def test_multi_interleaves_interests():
    assets = make_assets()
    batch = RetrievalBatch(assets, [[1, 4]])
    inter = batch.interest_scores()[0]
    out = MultiRoute(3).retrieve(batch, 6)[0]
    firsts = {int(ITEM_IDS[top_positions(inter[j], 1)[0]]) for j in range(2)}
    assert firsts == {i for i, _ in out[:len(firsts)]}


def test_cluster_allocation_and_route():
    assert allocate(np.array([3.0, 1.0]), 4).tolist() == [3, 1]
    assert allocate(np.array([1.0, 1.0, 1.0]), 4).sum() == 4
    route = ClusterRoute(level=0, seq_window=20, deficit_ratio=0.5, max_clusters=3)
    clusters, places = route.plan(np.array([1, 1, 2, 3]), np.array([2] * 10 + [3] * 10), 6)
    assert clusters.tolist() == [1] and places.tolist() == [6]   # cluster 1 is missing from seq
    assets = make_assets()
    batch = RetrievalBatch(assets, HISTORIES)
    out = route.retrieve(batch, 4)
    for row, items in enumerate(out):
        seq = set(batch.seq_top(20)[row].tolist())
        for item, _ in items:
            p = assets.positions([item])[0]
            assert p not in seq and item not in HISTORIES[row]


def test_cold_and_explore_only_rare_items():
    assets = make_assets()
    batch = RetrievalBatch(assets, HISTORIES)
    for route, cap in ((ColdRoute(max_freq=10), 10), (ExploreRoute(max_freq=5), 5)):
        out = route.retrieve(batch, 5)
        for history, items in zip(HISTORIES, out):
            for item, _ in items:
                p = assets.positions([item])[0]
                assert assets.items.train_freq[p] <= cap and item not in history
    codes = assets.items.codes[:, 0]
    for history, items in zip(HISTORIES, ExploreRoute(5).retrieve(batch, 5)):
        user = set(codes[assets.positions(history)].tolist())
        assert all(codes[assets.positions([i])[0]] in user for i, _ in items)
    # cold score definition on one request
    h = assets.positions(HISTORIES[0])
    rare = np.flatnonzero(assets.items.train_freq <= 10)
    sims = assets.items.vectors[h] @ assets.items.vectors[rare].T
    expect = 0.75 * sims.max(0) + 0.25 * sims[-1]
    expect[np.isin(rare, h)] = -np.inf
    got = ColdRoute(max_freq=10).retrieve(batch, 3)[0]
    assert [i for i, _ in got] == [int(ITEM_IDS[rare[t]]) for t in top_positions(expect, 3)]


def test_hashtag_vectors_are_normalised():
    from scipy import sparse

    bow = sparse.csr_matrix(np.array([[1, 1, 0, 0], [0, 1, 1, 0], [1, 0, 0, 0]], dtype=np.float32))
    vec = hashtag_vectors(bow)
    assert vec.shape == (3, 3)
    assert np.allclose(np.linalg.norm(vec[:2], axis=1), 1) and np.allclose(vec[2], 0)


# ---------------------------------------------------------------- retriever, stats, pools

def test_retriever_pools_and_stats():
    assets = make_assets()
    retriever = Retriever(assets, CFG)
    timings = {}
    outputs = retriever.outputs(HISTORIES, timings)
    pools = retriever.merge(outputs, timings=timings)
    assert set(timings) >= {"seq", "multi", "cf", "cluster", "cold", "explore", "merge", "encode"}
    for history, pool in zip(HISTORIES, pools):
        assert len(pool) >= min(CFG["budget"], N - len(history))
        assert not set(pool.items) & set(history)
        assert sum(pool.counts.values()) == len(pool)
    stats = RetrievalStats(CFG["quotas"], CFG["budget"], lambda item: 3)
    stats.add([7, 22, 25], outputs, pools)
    summary = stats.summary()
    assert summary["n_queries"] == 3 and set(summary["routes"]) == set(CFG["quotas"])
    assert all("pool_recall_without" in v for v in summary["routes"].values())
    assert summary["by_target_freq"]["1-10"]["n"] == 3
    assert freq_group(0) == "0" and freq_group(10) == "1-10" and freq_group(101) == "101+"


def test_train_fold_writer_roundtrip(tmp_path):
    import json

    assets = make_assets()
    retriever = Retriever(assets, CFG)
    pools = retriever.retrieve(HISTORIES)
    targets = [pools[0].items[5], 99999, pools[2].items[0]]
    routes = list(CFG["quotas"])
    writer = TrainFoldWriter(routes)
    writer.add(["a__3", "b__2", "c__4"], ["a", "b", "c"], targets, pools, fold=1)
    info = writer.save(tmp_path / "train" / "fold1.npz", tmp_path / "train" / "summary_fold1.parquet")
    assert info["n_queries"] == 3 and info["n_kept"] == 2
    (tmp_path / "meta.json").write_text(json.dumps({"routes": routes, "pool_version": "t"}))
    arrays = load_train_fold(tmp_path, 1)
    assert arrays["query_id"].tolist() == ["a__3", "c__4"]
    rows = list(iter_train_rows(tmp_path, 1, {"a__3": HISTORIES[0]}))
    assert rows[0]["candidates"] == pools[0].items and rows[0]["target_rank"] == 6
    assert rows[0]["route_ranks"] == pools[0].route_ranks
    got = rows[1]["route_scores"]["seq"]
    want = pools[2].route_scores["seq"]
    assert [g is None for g in got] == [w is None for w in want]


def test_settings_load_and_overrides():
    cfg = settings.load()
    assert all(q > 0 for q in cfg["quotas"].values()) and cfg["quotas"]["seq"] <= cfg["budget"]
    assert set(cfg["quotas"]) == set(settings.ROUTES)
    changed = settings.check(settings.apply_overrides(cfg, ["quotas.cf=100", "cold.history=20"]))
    assert changed["quotas"]["cf"] == 100 and changed["cold"]["history"] == 20 and cfg["quotas"]["cf"] != 100
    with pytest.raises(KeyError):
        settings.check(settings.apply_overrides(cfg, ['quotas.bogus=3']))


def test_fold_mismatch_refused(tmp_path, monkeypatch):
    from mmrr.v3.retrieval import run as rr

    assets = make_assets(fold=None)
    with pytest.raises(ValueError):
        rr.run_train_fold(CFG, assets, 0, tmp_path)
    with pytest.raises(PermissionError):
        rr.run_val(CFG, assets, tmp_path, "v", split="test")


def test_commands_are_discovered():
    from mmrr.v3.cli import discover

    found = discover()
    assert {"v3-retrieve", "v3-prerank", "v3-retrieval-tune", "v3-retrieval-e2e"} <= set(found)


def test_serving_adapters_share_one_batch(monkeypatch):
    from types import SimpleNamespace

    from mmrr.v3.retrieval import serving

    assets = make_assets()
    monkeypatch.setattr(serving, "load_assets", lambda cfg, user_model: assets)
    monkeypatch.setattr(serving, "_config", lambda spec: settings.check(dict(CFG)))
    ctx = SimpleNamespace(user_model=assets.backend)
    routes = serving.routes({}, ctx)
    assert set(routes) == set(CFG["quotas"])
    state = assets.backend.encode([HISTORIES[0]])
    outputs = {name: route.retrieve(state, CFG["quotas"][name]) for name, route in routes.items()}
    assert len(outputs["seq"][0]) == CFG["budget"]            # seq goes to the budget for the top-up
    first = routes["seq"].shared.batch(state)
    assert routes["cf"].shared.batch(state) is first          # one batch per request state
    run = serving.merge({}, ctx)
    single = {name: list(out[0]) for name, out in outputs.items()}       # how serve.py calls the merge
    pool = run(single, CFG["quotas"], CFG["budget"])[0]
    assert CFG["budget"] <= len(pool) <= sum(CFG["quotas"].values())
    batched = run(outputs, CFG["quotas"], CFG["budget"])                 # batched outputs work too
    assert len(batched) == 1 and batched[0].items == pool.items
    from mmrr.v3.slate.types import pool_sources

    assert all(isinstance(s, list) and all(r in CFG["quotas"] for r in s) for s in pool_sources(pool))


def test_multi_cluster_interests():
    from mmrr.v3.retrieval.batch import cluster_interests

    emb = np.eye(4, dtype=np.float32)
    clusters = np.array([0, 0, 1, 2])
    short = np.ones((1, 4), dtype=np.float32)
    out = cluster_interests([np.array([0, 1, 2])], clusters, emb, 3, short)
    assert out.shape == (1, 3, 4)
    assert np.allclose(out[0, 0] / np.linalg.norm(out[0, 0]), np.array([1, 1, 0, 0]) / np.sqrt(2))
    assert np.allclose(out[0, 1] / np.linalg.norm(out[0, 1]), [0, 0, 1, 0])
    assert np.allclose(out[0, 2], short[0])                      # no third cluster: short vector
    assets = make_assets()
    batch = RetrievalBatch(assets, HISTORIES)
    derived = MultiRoute(4, "clusters", 2).retrieve(batch, 8)
    for history, items in zip(HISTORIES, derived):
        assert len(items) <= 8 and not {i for i, _ in items} & set(history)


def test_merge_weighted_rrf_order():
    outputs = {"seq": [(1, 0.9), (2, 0.8)], "cf": [(3, 1.0), (2, 0.5)], "cold": [(3, 0.7)]}
    quotas = {"seq": 2, "cf": 2, "cold": 1}
    plain = merge_one(outputs, quotas, budget=3)
    assert plain.items == [3, 2, 1]                             # items recalled twice lead without weights
    weighted = merge_one(outputs, quotas, budget=3, weights={"seq": 10})
    assert weighted.items == [2, 1, 3]                          # seq order dominates
    assert weighted.route_ranks["cf"] == [2, None, 1]           # ranks are kept whatever the order


def test_fused_scores_match_backend():
    assets = make_assets()
    state = assets.backend.encode(HISTORIES)
    fused = RetrievalBatch(assets, HISTORIES, state, interests=("model", 2))
    user = fused.user_scores()
    assert ("interests", "model", 2) in fused._cache               # scored in the same product
    expected_user = assets.backend.score_all(state)
    expected_int = assets.backend.score_interests(state)
    assert np.array_equal(np.isinf(user), np.isinf(expected_user))
    assert np.allclose(np.where(np.isinf(user), 0, user), np.where(np.isinf(expected_user), 0, expected_user),
                       atol=1e-5)
    got = fused.interest_scores("model", 2)
    assert np.allclose(np.where(np.isinf(got), 0, got), np.where(np.isinf(expected_int), 0, expected_int), atol=1e-5)
    plain = RetrievalBatch(assets, HISTORIES, state)                 # no hint: separate products, same values
    assert np.allclose(np.nan_to_num(plain.interest_scores("model", 2), neginf=0), np.nan_to_num(got, neginf=0))
    assert np.allclose(np.nan_to_num(plain.user_scores(), neginf=0), np.nan_to_num(user, neginf=0))
