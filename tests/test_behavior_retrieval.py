from pathlib import Path
from unittest.mock import patch

import numpy as np
import pytest

from mmrr.artifacts import load_json
from mmrr.behavior import BehaviorIndex, behavior_candidate_record
from mmrr.data.schema import Sequence
from mmrr.eval.experiment import paired_bootstrap
from mmrr.io import read_jsonl
from mmrr.prepare import export_behavior_candidates, export_candidates


def test_direction_window_fusion_and_cold_fallback():
    index = BehaviorIndex([[1, 2, 3, 4, 5]], set(range(1, 8)))
    assert list(index.retrieve([1], "transition", 5)) == [2, 3, 4]
    assert not index.retrieve([5], "transition", 5)
    assert list(index.retrieve([1], "covisit", 5)) == [2, 3, 4, 5]

    hit = behavior_candidate_record(Sequence("hit", [1], 2), index, "hybrid", 3,
                                    {4: 0.9, 5: 0.8, 6: 0.7})
    assert hit["candidates"] == [4, 2, 3]
    assert hit["target_rank"] == 2
    assert hit["route_ranks"] == {"clip": [1, None, None], "covisit": [3, 1, 2],
                                  "transition": [3, 1, 2]}

    cold = behavior_candidate_record(Sequence("cold", [7], 6), index, "transition", 3)
    assert cold["candidates"] == [1, 2, 3]
    assert cold["target_rank"] is None
    assert cold["route_ranks"]["transition"] == [None, None, None]


def test_hybrid_export_replays_clip_and_fits_selected_users(tmp_path: Path):
    data = tmp_path / "microlens"
    data.mkdir()
    (data / "train.tsv").write_text("first\t1 2 3\nsecond\t1 4 5\n", encoding="utf-8")
    (data / "val.tsv").write_text("holdout\t1 4\n", encoding="utf-8")
    cache = tmp_path / "cache"
    cache.mkdir()
    vectors = np.eye(512, dtype=np.float32)[:6]
    for name, values in (("ids", np.arange(1, 7)), ("text", vectors), ("img", vectors),
                         ("has_img", np.ones(6, dtype=bool))):
        np.save(cache / f"item_{name}.npy", values)

    clip, train, replay, fresh = (tmp_path / f"{name}.jsonl" for name in ("clip", "train", "replay", "fresh"))
    with patch("mmrr.prepare.DATA_ROOT", tmp_path), patch("mmrr.data.loaders.paths.DATA_ROOT", tmp_path):
        export_candidates("microlens", "val", cache, clip, 3, 2, None)
        export_candidates("microlens", "train", cache, train, 3, 2, 1)
        export_behavior_candidates("microlens", "val", cache, replay, 3, 2, None, retriever="hybrid",
                                   clip_manifest=clip, train_manifest=train)
        export_behavior_candidates("microlens", "val", cache, fresh, 3, 2, None, retriever="hybrid",
                                   train_manifest=train)
        with pytest.raises(ValueError, match="user-fold"):
            export_behavior_candidates("microlens", "train", cache, tmp_path / "unsafe.jsonl",
                                       3, 2, None, retriever="transition")
    assert replay.read_bytes() == fresh.read_bytes()
    row = next(read_jsonl(replay))
    assert row["route_ranks"]["transition"][row["candidates"].index(4)] is None
    assert load_json(replay.with_suffix(".meta.json"))["n_behavior_train_users"] == 1


def test_cross_candidate_bootstrap_checks_targets_and_counts_new_hits():
    before = [{"user": "hit", "target": 1, "retrieval_rank": 6, "rank": 6},
              {"user": "miss", "target": 2, "retrieval_rank": None, "rank": None}]
    after = [before[0], {**before[1], "retrieval_rank": 2, "rank": 2}]
    with pytest.raises(ValueError, match="retrieval ranks"):
        paired_bootstrap(before, after, samples=10)
    result = paired_bootstrap(before, reversed(after), samples=10, retrieval_k=10)
    assert result["Recall@10"]["difference"] == result["HR@10"]["difference"] == 0.5
    with pytest.raises(ValueError, match="evaluation targets"):
        paired_bootstrap(before, [before[0], {**after[1], "target": 9}], samples=10, retrieval_k=10)
