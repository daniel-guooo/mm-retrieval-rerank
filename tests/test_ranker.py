import numpy as np
import pytest

from mmrr.data.schema import Sequence
from mmrr.eval.experiment import evaluate_natural, paired_bootstrap, ranked_shortlist
from mmrr.eval.ranking import candidate_record, rerank_record
from mmrr.ranker import FEATURES, ClipFeatures, cross_fitted_examples, user_folds


def test_user_folds_are_disjoint_and_repeatable():
    users = [str(i) for i in range(12)]
    folds = user_folds(users, 5, 2025)
    assert folds == user_folds(reversed(users), 5, 2025)
    assert set.union(*folds) == set(users)
    assert sum(map(len, folds)) == len(users)


def test_ranker_examples_use_fold_exclusions_and_natural_positives():
    vectors = np.eye(5, dtype=np.float32)
    clip = ClipFeatures({item: item - 1 for item in range(1, 6)}, vectors, vectors, {})
    observations = {"a": [1, 2], "b": [1, 3]}
    queries = [(Sequence("a", [1], 2), {2: 0.8, 4: 0.6}),
               (Sequence("b", [1], 3), {4: 0.8, 5: 0.6})]
    x, y, groups, stats = cross_fitted_examples(observations, queries, 2, 2, 2025, clip)
    np.testing.assert_array_equal(groups, [2])
    np.testing.assert_array_equal(y, [0, 1])
    assert sum(fold["queries"] for fold in stats) == 2
    assert sum(fold["queries_with_positive"] for fold in stats) == 1
    assert x[1, FEATURES.index("train_user_frequency")] == 0
    assert x[1, FEATURES.index("last_transition")] == 0
    assert np.isnan(x[1, FEATURES.index("transition_rank")])
    assert x[0, FEATURES.index("last_transition")] == 1


def test_top20_hit_rate_and_paired_difference_use_final_ranks():
    manifest = candidate_record(Sequence("u", [99], 21), list(range(1, 31)), [0.0] * 30)
    scores = [1.0 if item == 21 else 0.0 for item in manifest["candidates"]]
    baseline, baseline_ranks = evaluate_natural([manifest])
    ranked, ranked_ranks = evaluate_natural([manifest], [rerank_record(manifest, scores)])
    assert baseline["ranking_hit_rates"]["HR@20"] == baseline["recall"]["Recall@20"] == 0
    assert ranked["ranking_hit_rates"]["HR@20"] == 1 and ranked["recall"]["Recall@20"] == 0
    comparison = paired_bootstrap(baseline_ranks, ranked_ranks, ranking_k=20)
    assert comparison["HR@20"]["difference"] == 1

    shortlist = list(ranked_shortlist([manifest], [rerank_record(manifest, scores)], 20))
    assert shortlist[0]["candidates"][0] == 21 and shortlist[0]["target_rank"] == 1
    assert evaluate_natural(shortlist)[0]["candidate_recall"] == ranked["ranking_hit_rates"]["HR@20"]
    miss = candidate_record(Sequence("miss", [99], 31), manifest["candidates"], [0.0] * 30)
    with pytest.raises(ValueError, match="every user"):
        list(ranked_shortlist([manifest, miss], [rerank_record(manifest, scores)], 20))
