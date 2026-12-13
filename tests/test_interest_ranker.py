import math
from pathlib import Path

import numpy as np
import pytest

torch = pytest.importorskip("torch")

from mmrr import paths, prepare, ranker
from mmrr.artifacts import verified_sidecar
from mmrr.eval.experiment import evaluate_natural, ranking_movement
from mmrr.io import read_jsonl
from mmrr.models.interest_ranker import InterestRanker, ranking_loss
from mmrr.ranker_v2 import (fit_interest_ranker, load_interest_config, prepare_interest_training,
                            rank_interest_manifest)


def test_candidate_order_and_missing_features():
    torch.manual_seed(2025)
    model = InterestRanker(torch.randn(8, 5), torch.zeros(2), torch.ones(2), width=4, hidden=8,
                           history_length=3, dropout=0.1).eval()
    history = torch.tensor([[-1, 1, 2], [-1, -1, -1]])
    items = torch.tensor([[0, 3, 4], [3, 1, 5]])
    features = torch.zeros(2, 3, 2)
    features[0, 1, 1] = torch.nan
    scores = model(history, items, features)
    assert torch.isfinite(scores).all()
    order = [2, 0, 1]
    torch.testing.assert_close(model(history, items[:, order], features[:, order]), scores[:, order])
    target = torch.tensor([0, 1])
    for objective, expected in (("listwise", math.log(3)), ("pairwise", math.log(2))):
        loss = ranking_loss(torch.zeros(2, 3, requires_grad=True), target, objective)
        assert loss.item() == pytest.approx(expected)
        assert torch.isfinite(ranking_loss(scores, target, objective))


def test_movement_tracks_top10_retention_and_wide_candidate_promotions():
    before = [{"user": "a", "retrieval_rank": 5, "rank": 1}, {"user": "b", "retrieval_rank": 222, "rank": 30},
              {"user": "c", "retrieval_rank": 8, "rank": 2}, {"user": "d", "retrieval_rank": None, "rank": None}]
    after = [dict(row, rank=rank) for row, rank in zip(before, [4, 7, 21, None], strict=True)]
    groups = ranking_movement(before, after, 10, depth=400)["cohorts"]
    assert groups["all_recalled"]["n_recalled"] == 3
    assert groups["all_recalled"]["retention_rate"] == 0.5
    assert groups["retrieval_1_100"]["lost"] == 1
    assert groups["retrieval_101_plus"]["promoted"] == 1


def test_cpu_train_export_and_evaluate_fixed_candidates(tmp_path, monkeypatch):
    dataset = tmp_path / "microlens"
    dataset.mkdir()
    (dataset / "train.tsv").write_text("a\t1 2\nb\t1 2\nc\t1 2\nd\t1 2\n", encoding="utf-8")
    (dataset / "val.tsv").write_text("x\t1 2\ny\t1 6\n", encoding="utf-8")
    for module in (paths, prepare, ranker):
        monkeypatch.setattr(module, "DATA_ROOT", tmp_path)
    cache = tmp_path / "clip"
    cache.mkdir()
    vectors = np.eye(6, 512, dtype=np.float32)
    for name, array in {"item_ids": np.arange(1, 7), "item_text": vectors, "item_img": vectors,
                        "item_has_img": np.ones(6, dtype=bool)}.items():
        np.save(cache / f"{name}.npy", array)
    config = load_interest_config(Path(__file__).resolve().parents[1] / "configs" / "v2" / "e2.json")
    config.update(candidate_budget=2, folds=2, content_width=4)
    config["training"].update(epochs=1, batch_size=2)
    train, val = tmp_path / "train.jsonl", tmp_path / "val.jsonl"
    prepare.export_candidates("microlens", "train", cache, train, 2, 2, None)
    prepare.export_behavior_candidates("microlens", "val", cache, val, 2, 2, None, retriever="hybrid")
    groups, model, ranked = (tmp_path / name for name in ("groups", "model", "ranked"))
    prepare_interest_training("microlens", cache, train, groups, config)
    with np.load(groups / "groups.npz", allow_pickle=False) as arrays:
        assert len(arrays["targets"]) == 4
        assert all(stats == 2 for stats in np.bincount(arrays["fold"])[1:])
        assert all(user in ranker.user_folds("abcd", 2, config["seed"])[fold - 1]
                   for user, fold in zip(arrays["users"], arrays["fold"], strict=True))
    fit_interest_ranker("microlens", cache, groups, model, config, threads=1, objective="listwise")
    rank_interest_manifest("microlens", cache, val, model, ranked, benchmark_users=1, batch_size=2, threads=1)
    scores = ranked / "scores.jsonl"
    assert verified_sidecar(scores)["candidate_sha256"] == verified_sidecar(val, "manifest_sha256")["manifest_sha256"]
    metrics, rank_rows = evaluate_natural(read_jsonl(val), read_jsonl(scores))
    assert metrics["candidate_recall"] == 0.5 and metrics["n_scored"] == 2
    assert rank_rows[1]["rank"] is None
