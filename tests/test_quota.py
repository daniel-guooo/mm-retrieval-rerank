import pytest

pytest.importorskip("torch")

from mmrr.eval.experiment import retrieval_movement
from mmrr.retrieval_v2 import merge_routes


def test_tower_quota_reserves_only_new_members_and_preserves_three_route_head():
    routes = {"clip": {8: 2, 1: 1, 2: 1, 3: 1, 4: 1}, "covisit": {}, "transition": {},
              "two_tower": {4: 8, 99: 6, 8: 5, 5: 4, 6: 3}}
    weights = dict.fromkeys(routes, 1)
    ids, scores, filtered, ranks, fill = merge_routes([8], routes, set(range(1, 9)), [7], 4, weights, 60,
                                                       tower_quota=2)
    assert set(ids) == {1, 2, 5, 6}
    assert len(ids) == 4 and fill == []
    assert scores == sorted(scores, reverse=True)
    assert list(filtered["two_tower"]) == [4, 5, 6]
    assert ranks["two_tower"][5] == 2


def test_unused_quota_returns_to_the_base_and_short_pool_stays_unique():
    routes = {"clip": {1: 1, 2: 1}, "two_tower": {2: 1, 4: 1}}
    weights = dict.fromkeys(routes, 1)
    ids, _, _, _, fill = merge_routes([], routes, {1, 2, 3, 4}, [2, 3, 4], 4, weights, 60, tower_quota=2)
    assert set(ids) == {1, 2, 3, 4}
    assert len(ids) == len(set(ids)) and fill == [3]
    with pytest.raises(ValueError, match="quota"):
        merge_routes([], routes, {1, 2, 3, 4}, [], 2, weights, 60, tower_quota=2)


def test_retrieval_movement_separates_new_top_hits_and_baseline_retention():
    base = [{"user": "same", "retrieval_rank": 5, "rank": 4},
            {"user": "lost", "retrieval_rank": 6, "rank": 8},
            {"user": "gain", "retrieval_rank": None, "rank": None}]
    variant = [dict(base[2], retrieval_rank=70, rank=9), dict(base[0], rank=1),
               dict(base[1], retrieval_rank=None, rank=None)]
    movement = retrieval_movement(base, variant, 10)
    assert movement["baseline_retention_rate"] == 0.5
    assert movement["retained_baseline_hits"] == 1
    assert movement["cohorts"]["newly_recalled"]["variant_hits"] == 1
    assert movement["cohorts"]["dropped"]["baseline_hits"] == 1
