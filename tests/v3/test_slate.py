"""WS7 slate rules, metrics and batch export on a synthetic catalog (<= 200 items, CPU only)."""
import json
import math

import numpy as np
import pandas as pd
import pytest

from mmrr.v3 import contracts, paths
from mmrr.v3.config import load_config
from mmrr.v3.slate import batch
from mmrr.v3.slate import metrics as slate_metrics
from mmrr.v3.slate.items import SlateItems
from mmrr.v3.slate.policy import (
    SCHEMA, SlatePolicy, check_config, cold_tail, disperse, mmr_order, popularity_slate, ranker_order, with_rules,
)
from mmrr.v3.slate.types import Pool, rank_of

N = 120


def toy_items(n=N, clusters=4, seed=0):
    """Items 1..n; cluster = (id - 1) % clusters; vectors = cluster centre + small noise."""
    rng = np.random.default_rng(seed)
    centres = np.eye(16)[:clusters] * 3.0
    ids = np.arange(1, n + 1)
    level1 = (ids - 1) % clusters
    vectors = centres[level1] + 0.05 * rng.standard_normal((n, 16))
    vectors /= np.linalg.norm(vectors, axis=1, keepdims=True)
    tags = np.where(ids % 5 == 0, -1, (ids - 1) % 7)
    freq = np.where(ids % 3 == 0, 2, 50 + ids)                # every third item is "cold" (freq 2)
    return SlateItems(ids, vectors.astype(np.float32), level1, tags, freq, {"toy": True})


def base_cfg(**overrides):
    cfg = load_config(paths.CONFIG_DIR / "slate.json", SCHEMA)
    return with_rules(cfg, **overrides) if overrides else cfg


def pool_and_scores(n=60, routes=None):
    items = list(range(1, n + 1))
    scores = np.linspace(1.0, 0.0, n)                      # ranker order == id order
    table = {}
    for name, members in (routes or {}).items():
        table[name] = [1 if i in members else None for i in items]
    return Pool(items, route_ranks=table), scores


def test_shipped_configs_parse():
    from mmrr.v3.serve import SCHEMA as SERVE_SCHEMA

    check_config(load_config(paths.CONFIG_DIR / "slate.json", SCHEMA))
    load_config(paths.CONFIG_DIR / "serve.json", SERVE_SCHEMA)


def test_config_rejects_bad_values():
    cfg = base_cfg()
    with pytest.raises(ValueError):
        check_config({**cfg, "mmr": {"enabled": True, "lambda": 1.5}})
    with pytest.raises(ValueError):
        check_config({**cfg, "dispersal": {**cfg["dispersal"], "adjacent_keys": ["colour"]}})
    with pytest.raises(KeyError):
        check_config({**cfg, "typo": 1})


def test_ranker_order_breaks_ties_by_item_id():
    items = np.array([9, 3, 5, 1])
    scores = np.array([0.5, 0.9, 0.5, 0.5])
    assert items[ranker_order(items, scores)].tolist() == [3, 1, 5, 9]


def test_all_rules_off_keeps_ranker_order_and_reasons_rank():
    items = toy_items()
    policy = SlatePolicy(items, base_cfg(mmr=False, dispersal=False, explore=False))
    pool, scores = pool_and_scores()
    slate = policy.arrange(pool, scores)
    assert slate.items == list(range(1, 11))
    assert slate.reasons == ["rank"] * 10
    assert slate.ranker_ranks == list(range(1, 11))
    assert slate.order[:12] == list(range(1, 13)) and len(slate.order) == 60


def clustered_scores(n=60):
    """Ranker puts every odd id (cluster 0 when clusters=2) ahead of every even id."""
    return np.array([2.0 - i / 100 if i % 2 == 1 else 1.0 - i / 100 for i in range(1, n + 1)])


def test_mmr_lambda_one_is_identity_and_small_lambda_diversifies():
    items = toy_items(clusters=2)
    pool, scores = Pool(list(range(1, 61))), clustered_scores()
    same = SlatePolicy(items, base_cfg(mmr=True, mmr_lambda=1.0, dispersal=False, explore=False)).arrange(pool, scores)
    assert same.items == list(range(1, 21, 2))
    diverse = SlatePolicy(items, base_cfg(mmr=True, mmr_lambda=0.3, dispersal=False, explore=False)).arrange(pool, scores)
    assert diverse.items[0] == 1                            # first pick is always the ranker's best
    assert "mmr_swap" in diverse.reasons
    sims = lambda ids: slate_metrics.list_stats(items, [ids])["ILD@10"]  # noqa: E731
    assert sims(diverse.items) >= sims(same.items)


def test_mmr_order_flags_only_out_of_order_picks():
    vectors = np.array([[1.0, 0.0], [1.0, 0.0], [0.0, 1.0]])
    order, swapped = mmr_order(np.array([1.0, 0.9, 0.8]), vectors, 0.5)
    assert order == [0, 2, 1] and swapped == [False, True, False]
    order, swapped = mmr_order(np.array([1.0, 0.9, 0.8]), vectors, 0.5, steps=1)
    assert order == [0] and swapped == [False]


def test_dispersal_breaks_adjacent_clusters_and_caps_top10():
    items = toy_items(clusters=2)                           # odd ids cluster 0, even ids cluster 1
    pool, scores = Pool(list(range(1, 61))), clustered_scores()
    cfg = base_cfg(mmr=False, dispersal=True, explore=False)
    cfg["dispersal"] = {**cfg["dispersal"], "adjacent_keys": ["semantic_id_level1"], "max_per_cluster": 10}
    slate = SlatePolicy(items, check_config(cfg)).arrange(pool, scores)
    level1 = items.l1(items.rows(slate.items))
    assert all(a != b for a, b in zip(level1, level1[1:]))
    assert max(np.bincount(level1)) <= 5 and len(slate.items) == 10
    cfg["dispersal"] = {**cfg["dispersal"], "adjacent_keys": [], "max_per_cluster": 3}
    capped = SlatePolicy(items, check_config(cfg)).arrange(pool, scores)
    counts = np.bincount(items.l1(items.rows(capped.items)))
    assert counts.max() <= 7 and "dispersal_swap" in capped.reasons
    assert capped.items[:3] == [1, 3, 5]                    # first three of cluster 0 stay


def test_dispersal_still_fills_when_constraints_cannot_hold():
    level1 = np.zeros(12, dtype=np.int64)
    tags = np.full(12, -1)
    out, flags = disperse(list(range(12)), level1, tags, 10, adjacent_keys=["semantic_id_level1"],
                          max_per_cluster=3, cap_window=10)
    assert out == list(range(12)) and not any(flags)


def test_explore_slot_routes_threshold_and_presence():
    items = toy_items()
    cfg = base_cfg(mmr=False, dispersal=False, explore=True)
    pool, scores = pool_and_scores(routes={"seq": set(range(1, 61)), "explore": {20}, "cold": {30}})
    slate = SlatePolicy(items, cfg).arrange(pool, scores)
    assert slate.items[7] == 20 and slate.reasons[7] == "explore"
    assert slate.items[:7] == list(range(1, 8)) and slate.items[8:] == [8, 9]
    assert slate.applied["explore"] == "inserted" and "explore" in slate.sources[7]
    present = SlatePolicy(items, cfg).arrange(*pool_and_scores(routes={"seq": set(range(1, 61)), "explore": {3}}))
    assert present.applied["explore"] == "already_present" and "explore" not in present.reasons
    strict = check_config({**cfg, "explore": {**cfg["explore"], "min_ratio": 5.0}})
    assert SlatePolicy(items, strict).arrange(pool, scores).applied["explore"] == "below_threshold"
    outside = SlatePolicy(items, cfg).arrange(*pool_and_scores(routes={"seq": set(range(1, 61)), "cold": {59}}))
    assert outside.applied["explore"] == "no_candidate"     # explore item must sit in the top-50 window


def test_explore_falls_back_to_train_frequency_without_routes():
    items = toy_items()                                     # ids divisible by 3 have train_freq 2
    cfg = base_cfg(mmr=False, dispersal=False, explore=True)
    head = [1, 2, 4, 5, 7, 8, 10, 11, 13, 14, 16, 17, 21, 22]
    pool = Pool(head + list(range(90, 120)))
    scores = np.concatenate([np.linspace(1.0, 0.8, len(head)), np.zeros(30)])
    slate = SlatePolicy(items, cfg).arrange(pool, scores)
    assert slate.items[7] == 21 and slate.reasons[7] == "explore"


def test_slate_row_contract_and_determinism():
    items = toy_items()
    policy = SlatePolicy(items, base_cfg())
    pool, scores = pool_and_scores(routes={"seq": set(range(1, 61)), "cold": {12}})
    a, b = policy.arrange(pool, scores), policy.arrange(pool, scores)
    assert a.items == b.items and a.reasons == b.reasons
    row = a.to_row("u1__4", "u1", target=a.items[2])
    contracts.validate_slate_row(row)
    assert row["target_rank"] == 3 and len(row["reasons"]) == len(row["items"]) == 10
    assert set(row["reasons"]) <= {"rank", "mmr_swap", "dispersal_swap", "explore"}


def test_arrange_rejects_bad_input():
    policy = SlatePolicy(toy_items(), base_cfg())
    with pytest.raises(ValueError):
        policy.arrange(Pool([1, 2, 3]), np.array([1.0, 0.5]))
    with pytest.raises(ValueError):
        policy.arrange(Pool([1, 2, 3]), np.array([1.0, np.nan, 0.5]))


def test_unknown_items_get_zero_similarity_and_no_cluster():
    items = toy_items()
    rows = items.rows([1, 99999])
    assert rows[1] == len(items) and items.l1(rows)[1] == -1 and not items.vec(rows)[1].any()


def test_popularity_slate_has_explore_slot_and_is_stable():
    items = toy_items()
    popularity = items.popularity()
    explore = base_cfg()["explore"]
    cold = cold_tail(items, popularity, explore["fallback_max_train_freq"])
    a = popularity_slate(items, popularity, 10, explore=explore, request_key="r1", cold=cold)
    b = popularity_slate(items, popularity, 10, explore=explore, request_key="r1")
    assert a.items == b.items and len(a.items) == 10 and a.reasons[7] == "explore"
    assert a.items[:7] == popularity[:7] and items.freq(items.rows([a.items[7]]))[0] <= 10
    assert popularity_slate(items, popularity, 5, explore=explore).reasons == ["popularity"] * 5


def test_list_metrics():
    items = toy_items(clusters=4)
    same_cluster = [1, 5, 9, 13]
    mixed = [1, 2, 3, 4]
    stats_same = slate_metrics.list_stats(items, [same_cluster], k=4)
    stats_mixed = slate_metrics.list_stats(items, [mixed], k=4)
    assert stats_same["ILD@4"] < 0.05 < stats_mixed["ILD@4"]
    assert stats_same["cluster_entropy@4"] == 0.0
    assert math.isclose(stats_mixed["cluster_entropy@4"], 2.0)
    assert math.isclose(stats_mixed["coverage@4"], 4 / len(items))
    assert slate_metrics.gini(np.ones(10)) == pytest.approx(0.0, abs=1e-9)
    assert slate_metrics.gini(np.array([0, 0, 0, 10.0])) > 0.7
    acc = slate_metrics.accuracy([1, None, 12], [3, 1, 6], items)
    assert acc["HR@10"] == pytest.approx(1 / 3) and acc["n_lowfreq_queries"] == 2 and acc["lowfreq_HR@10"] == 0.5


def test_choose_lambda_stops_at_first_violation():
    curve = [{"lambda": 1.0, "ndcg_drop": 0.0}, {"lambda": 0.8, "ndcg_drop": 0.0005},
             {"lambda": 0.6, "ndcg_drop": 0.002}, {"lambda": 0.4, "ndcg_drop": 0.0008}]
    assert batch.choose_lambda(curve, 0.001) == 0.8
    assert batch.choose_lambda([{"lambda": 1.0, "ndcg_drop": 0.0}, {"lambda": 0.9, "ndcg_drop": 0.01}], 0.001) == 1.0


def write_toy_inputs(tmp_path, n_users=6, n_cand=60):
    rng = np.random.default_rng(1)
    users = [f"u{i}" for i in range(n_users)]
    queries, cands, scores = [], [], []
    for index, user in enumerate(users):
        candidates = [int(c) for c in rng.permutation(np.arange(1, N + 1))[:n_cand]]
        target = candidates[index * 3] if index < n_users - 1 else 999      # last user: target not in pool
        history = [int(x) for x in rng.integers(1, N, 4)]
        queries.append((f"{user}__4", user, "val", -1, 4, history, target, 4))
        route = {"clip": [1.0] * n_cand, "covisit": [None] * n_cand}
        cands.append({"user": user, "history": history, "target": target, "candidates": candidates,
                      "scores": [1.0 / (r + 1) for r in range(n_cand)], "route_scores": route,
                      "route_ranks": {"clip": list(range(1, n_cand + 1)), "covisit": [None] * n_cand}})
        scores.append({"user": user, "target": target, "candidates": candidates,
                       "scores": [float(s) for s in rng.standard_normal(n_cand)]})
    frame = pd.DataFrame.from_records(queries, columns=contracts.QUERY_COLUMNS)
    contracts.write_queries(frame, tmp_path / "val.parquet", "val", 50)
    for name, rows in (("cands.jsonl", cands), ("scores.jsonl", scores)):
        (tmp_path / name).write_text("".join(json.dumps(r) + "\n" for r in rows), encoding="utf-8")
    return tmp_path / "cands.jsonl", tmp_path / "scores.jsonl", tmp_path / "val.parquet"


def test_batch_load_run_export_roundtrip(tmp_path):
    items = toy_items()
    cands, scores, table = write_toy_inputs(tmp_path)
    queries, info = batch.load_queries(cands, scores, table)
    assert [q.query_id for q in queries][:2] == ["u0__4", "u1__4"] and info["n_queries"] == 6
    cfg = base_cfg()
    policy = SlatePolicy(items, cfg)
    slates = batch.run(queries, policy)
    result = batch.evaluate(queries, slates, items, cfg, samples=50)
    before = batch.ranks_before(queries)
    assert before["u5__4"] is None and result["before"]["n_queries"] == 6
    assert {"NDCG@10", "HR@10"} <= set(result["paired"])
    meta = batch.export(tmp_path / "out", queries, slates, policy, info, result,
                        {"fallbacks": ["v2_retrieval"], "fallback_level": 2}, {"sweep.json": {"x": 1}})
    rows = [json.loads(line) for line in (tmp_path / "out" / "slate.jsonl").read_text().splitlines()]
    for row in rows:
        contracts.validate_slate_row(row)
        assert row["fallback_level"] == 2 and row["fallbacks"] == ["v2_retrieval"]
    ranks = [json.loads(line) for line in (tmp_path / "out" / "ranks.jsonl").read_text().splitlines()]
    assert [r["rank"] for r in ranks] == [rank_of(s.order, q.target) for q, s in zip(queries, slates)]
    assert meta["n_queries"] == 6 and "sweep.json" in meta["files"]


def test_batch_rejects_mismatched_scores(tmp_path):
    cands, scores, table = write_toy_inputs(tmp_path)
    rows = [json.loads(line) for line in scores.read_text().splitlines()]
    rows[0]["candidates"] = rows[0]["candidates"][::-1]
    scores.write_text("".join(json.dumps(r) + "\n" for r in rows), encoding="utf-8")
    with pytest.raises(contracts.ContractError):
        batch.load_queries(cands, scores, table)


def test_sweep_on_toy_data_reports_curves_and_ablations(tmp_path):
    items = toy_items()
    cands, scores, table = write_toy_inputs(tmp_path)
    queries, _ = batch.load_queries(cands, scores, table)
    cfg = base_cfg()
    cfg["lambda_grid"] = [1.0, 0.7]
    result = batch.sweep(queries, items, check_config(cfg), log=lambda *_: None)
    assert result["chosen_lambda"] in (1.0, 0.7)
    assert {"none", "mmr", "dispersal", "explore", "all"} <= set(result["ablations"])
    assert len(result["curve_mmr_only"]) == len(result["curve_with_rules"]) == 2
