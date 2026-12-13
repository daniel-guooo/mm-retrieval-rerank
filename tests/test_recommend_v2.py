from types import SimpleNamespace

import numpy as np
import pytest

pytest.importorskip("torch")

from mmrr import recommend_v2
from mmrr.eval.ranking import candidate_record
from mmrr.slate import SlatePolicy


def catalog():
    vectors = np.array([[1, 0, 0], [1, 0, 0], [0, 1, 0], [0, 0, 1]], dtype=np.float32)
    return SimpleNamespace(ids=np.array([1, 2, 3, 4]), text=vectors, cover=vectors, mask=np.ones((4, 2), dtype=bool))


def test_slate_preserves_order_without_rule_and_fills_after_near_duplicate():
    static = catalog()
    disabled = SlatePolicy(static).build([1, 1, 2, 3, 4], 3)
    assert disabled.order == [1, 2, 3, 4]
    assert disabled.changes == [{"item_id": 1, "from": 2, "to": None, "reason": "duplicate_id"}]
    policy = SlatePolicy(static, threshold=0.95, window=4)
    result = policy.build([1, 2, 3, 4], 3)
    assert result.order == [1, 3, 4, 2]
    assert policy.mean_similarity(result.order[:3]) == 0
    changes = {row["item_id"]: row for row in result.changes}
    assert changes[2] == {"item_id": 2, "from": 2, "to": 4, "reason": "near_duplicate", "cosine": 1.0}
    assert changes[4]["reason"] == "promoted_for_diversity"
    shortage = SlatePolicy(static, threshold=0.95, window=2).build([1, 2, 3, 4], 2)
    assert shortage.order == [1, 2, 3, 4]
    assert shortage.changes[0]["reason"] == "near_duplicate_backfill"


def test_recommendation_falls_back_on_retrieval_and_ranking_failures(monkeypatch):
    class Search:
        catalog = {1, 2, 3, 4}
        tower = True
        behavior = object()

        def records(self, sequences, k, *, stats, skip_tower):
            if not skip_tower:
                raise RuntimeError("tower unavailable")
            seq = sequences[0]
            candidates = [item for item in (1, 2, 3, 4) if item not in seq.history][:k]
            yield candidate_record(seq, candidates, [0.0] * len(candidates))

    def fail(*args, **kwargs):
        raise RuntimeError("ranking unavailable")

    monkeypatch.setattr(recommend_v2, "rank_features", lambda row, *_: np.arange(len(row["candidates"])))
    interest = SimpleNamespace(k=4, score=fail)
    booster = SimpleNamespace(predict=lambda features, **_: features)
    pipeline = recommend_v2.RecommendationPipeline(
        Search(), SlatePolicy(catalog()), length=5, interest=interest,
        lightgbm=(booster, {"k": 4, "model_sha256": "lightgbm-checkpoint"}, None),
    )
    result = pipeline.recommend("user-test", [99, 1], 4, 2)
    assert result["items"] == [4, 3] and result["candidate_count"] == 3
    assert result["model_version"] == "lightgbm-checkpoint"
    assert set(result["fallbacks"]) == {"unknown_history_items_ignored", "retrieval_tower_failed",
                                       "candidate_shortfall", "interest_ranking_failed"}
    booster.predict = fail
    assert pipeline.recommend("user-test", [1], 4, 2)["model_version"] == "rrf"
    empty = pipeline.recommend("user-test", [], 4, 2)
    assert empty["model_version"] == "train-popularity" and empty["items"] == [1, 2]
