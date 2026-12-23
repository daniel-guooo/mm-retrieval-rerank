"""Aligner loss experiment (scripts/v3/align_supcon.py): baseline parity, multi-positive loss, leakage, eval."""
import importlib.util
import json
from pathlib import Path

import numpy as np
import pytest
import torch
import torch.nn.functional as F

from mmrr.v3.items import align, features
from mmrr.v3.items.behavior import TrainingBehavior
from mmrr.v3.items.store import ItemStore
from test_items import CFG, _write_split, toy  # noqa: F401 - toy is a fixture

SCRIPT = Path(__file__).resolve().parents[2] / "scripts" / "v3" / "align_supcon.py"
spec = importlib.util.spec_from_file_location("align_supcon", SCRIPT)
exp = importlib.util.module_from_spec(spec)
spec.loader.exec_module(exp)


def _vectors(items, loss, fold=None, seed=2025):
    return np.load(align.vector_dir(items, exp.version_name(loss, seed, 2025), fold) / "vectors.npy")


def test_infonce_is_byte_identical_to_the_frozen_aligner(toy):  # noqa: F811
    features.build(toy["data"], toy["output"], toy["items"], CFG)
    for fold in (None, 2):
        align.run(toy["data"], toy["items"], CFG, fold)
        exp.run(toy["data"], toy["items"], CFG, fold, "infonce", 2025)
        frozen = np.load(align.vector_dir(toy["items"], "aligned_v1", fold) / "vectors.npy")
        assert np.array_equal(frozen, _vectors(toy["items"], "infonce", fold))


def test_partner_strength_is_directed_and_sums_repeats():
    a, b = np.array([0, 0, 1]), np.array([1, 1, 2])
    s = exp.partner_strength(a, b, np.array([1.0, 1.0, 4.0]), 4)
    assert s[0, 1] == pytest.approx(1.0) and s[1, 2] == pytest.approx(2.0)  # weights over their mean (2.0)
    assert s[1, 0] == 0 and int((s > 0).sum()) == 2


def test_multi_positive_loss_matches_by_hand_and_reduces_to_infonce():
    logits = torch.tensor([[2.0, 1.0, 0.0], [0.0, 3.0, 1.0], [1.0, 1.0, 0.0]], requires_grad=True)
    clash = torch.tensor([[False, False, False], [True, False, False], [False, False, False]])
    log_p = F.log_softmax(logits.detach().masked_fill(clash, float("-inf")), dim=1)
    # row 0 has two partners with weights 3 : 1, rows 1 and 2 only their own
    rows, cols = torch.tensor([0, 0, 1, 2]), torch.tensor([0, 1, 1, 2])
    weights = torch.tensor([3.0, 1.0, 5.0, 1.0])
    expected = -(0.75 * log_p[0, 0] + 0.25 * log_p[0, 1] + log_p[1, 1] + log_p[2, 2]) / 3
    loss = exp.multi_positive_loss(logits, clash, rows, cols, weights)
    assert loss.item() == pytest.approx(expected.item(), abs=1e-6)
    loss.backward()
    targets = torch.tensor([[0.75, 0.25, 0.0], [0.0, 1.0, 0.0], [0.0, 0.0, 1.0]])
    assert torch.allclose(logits.grad, (log_p.exp() - targets) / 3, atol=1e-6)  # softmax minus targets
    own = torch.arange(3)
    assert exp.multi_positive_loss(logits, clash, own, own, torch.ones(3)).item() == pytest.approx(
        F.cross_entropy(logits.masked_fill(clash, float("-inf")), own).item())


@pytest.mark.parametrize("loss", ["supcon", "supcon_weighted"])
def test_supcon_versions_are_deterministic_new_and_leak_free(toy, tmp_path, loss):  # noqa: F811
    fold = 1
    features.build(toy["data"], toy["output"], toy["items"], CFG)
    exp.run(toy["data"], toy["items"], CFG, fold, "infonce", 2025)
    result = exp.run(toy["data"], toy["items"], CFG, fold, loss, 2025)
    assert not result["skipped"] and exp.run(toy["data"], toy["items"], CFG, fold, loss, 2025)["skipped"]
    before = _vectors(toy["items"], loss, fold)
    assert not np.array_equal(before, _vectors(toy["items"], "infonce", fold))
    meta = json.loads((align.vector_dir(toy["items"], exp.NAMES[loss], fold) / "meta.json").read_text("utf-8"))
    assert meta["config"]["align_loss"] == loss and meta["history"][-1]["positives_per_row"] >= 1

    # fold-k, validation and test users are invisible to the fold-k version, partners included
    behavior = TrainingBehavior.load(toy["data"], "microlens", 5, 2025)
    rng = np.random.default_rng(99)
    _write_split(toy["data"] / "microlens" / "train.tsv",
                 [(u, rng.choice(toy["item_ids"], size=6, replace=False).tolist()
                   if behavior.assignment[u] == fold else items) for u, items in toy["users"]])
    for split in ("val", "test"):
        _write_split(toy["data"] / "microlens" / f"{split}.tsv", [(f"{split}x", toy["item_ids"][:20].tolist())])
    other = tmp_path / "items2"
    features.build(toy["data"], toy["output"], other, CFG)
    exp.run(toy["data"], other, CFG, fold, loss, 2025)
    assert np.array_equal(before, _vectors(other, loss, fold))


def test_batch_stats_counts_extra_positives():
    a, b = np.array([0, 0, 1]), np.array([1, 2, 2])
    freq = np.array([3, 200, 5])
    stats = exp.batch_stats(a, b, np.ones(3), freq, {"align_batch": 64}, seed=0, batches=2)
    # 2/3 of the rows have anchor 0, whose other partner fills 2/3 (item 2) or 1/3 (item 1) of the 64 columns
    assert stats["rows_with_extra_positives"] == pytest.approx(2 / 3, abs=0.12)
    assert stats["positives_per_row_mean"] == pytest.approx(1 + 64 / 3, abs=4)
    assert stats["sampled_partner"]["share_freq_gt_100"] == pytest.approx(1 / 3, abs=0.2)


def test_paired_difference_averages_seeds_per_query():
    base = [[1, 500, None, 3], [1, 500, None, 500]]
    variant = [[1, 2, None, 3], [1, 2, None, 3]]
    row = exp.paired(base, variant, 400)
    assert row["baseline"] == pytest.approx(0.375) and row["variant"] == pytest.approx(0.75)
    assert row["diff"] == pytest.approx(0.375) and row["ci_low"] <= row["diff"] <= row["ci_high"]


def test_evaluate_writes_summary_and_run_records(toy, tmp_path):  # noqa: F811
    from mmrr.v3 import contracts
    from mmrr.v3.data import queries

    features.build(toy["data"], toy["output"], toy["items"], CFG)
    for loss in ("infonce", "supcon"):
        for seed in (2025, 2026):
            exp.run(toy["data"], toy["items"], CFG, None, loss, seed)
    queries.export(toy["data"], tmp_path / "queries", {"dataset": "microlens", "history_len": 50,
                                                       "short_history_len": 5, "folds": 5, "seed": 2025})
    summary = exp.evaluate_losses(ItemStore.local(toy["items"]), tmp_path / "queries", CFG, ["supcon"], [2025, 2026],
                                  tmp_path / "eval", save_runs=True, runs_dir=tmp_path / "runs")
    assert set(summary["splits"]["val"]["vs_infonce"]["supcon"]["all/Recall@10"]) == {"s2025", "s2026", "pooled"}
    records = contracts.load_run_records(tmp_path / "runs")
    assert {r["run_id"] for r in records} == {f"ws3-knn-aligned_supcon-max_last-h{h}-s{s}"
                                              for h in (50, 5) for s in (2025, 2026)}
