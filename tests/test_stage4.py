from collections import Counter

import torch

from mmrr.data.schema import Sequence
from mmrr.eval.experiment import evaluate_natural
from mmrr.eval.ranking import candidate_record
from mmrr.models.preference import pairwise_margin_loss
from mmrr.sequence import SASRec, training_windows
from mmrr.shortlist_training import mixed_pairs


def test_sequence_model_is_causal_and_windows_keep_all_transitions():
    model = SASRec(10, length=3, width=8, heads=2, layers=1, dropout=0).eval()
    with torch.no_grad():
        a = model(torch.tensor([[1, 2, 3]]))
        b = model(torch.tensor([[1, 2, 9]]))
    torch.testing.assert_close(a[:, :2], b[:, :2])
    windows = training_windows([[1, 2, 3, 4, 5, 6]], {i: i for i in range(1, 7)}, 3)
    assert windows.tolist() == [[1, 2, 3, 4], [4, 5, 6, 0]]


def test_pairwise_gradients_and_mixed_samples_exclude_observed():
    margins = torch.tensor([2.0, -1.0, -1.0, 2.0], requires_grad=True)
    loss = pairwise_margin_loss(margins)
    torch.testing.assert_close(loss, torch.nn.functional.softplus(torch.tensor([-3.0, 3.0])).mean())
    loss.backward()
    assert torch.all(margins.grad[::2] < 0) and torch.all(margins.grad[1::2] > 0)
    row = {"user": "u", "history": [20], "target": 1, "target_rank": 1, "fold": 1,
           "candidates": list(range(1, 13))}
    observed = [20, 2, 11, 1]
    counts = Counter()
    pairs = list(mixed_pairs([row, {**row, "target_rank": None}], {"u": observed}, list(range(1, 26)), 2025, counts))
    assert [pair["negative_source"] for pair in pairs] == ["shortlist_head", "shortlist_tail", "random"]
    assert all(pair["negative_item"] not in observed for pair in pairs)
    assert pairs[-1]["negative_item"] not in row["candidates"]
    assert counts["shortlists"] == 2 and counts["paired_users"] == 1


def test_content_and_popularity_slices_include_all_users():
    seqs = [Sequence("u", [99], 1), Sequence("v", [99], 2), Sequence("w", [99], 3)]
    manifest = [candidate_record(seq, items, [1, 0]) for seq, items in zip(seqs, [[1, 8], [2, 8], [7, 8]])]
    reference = [candidate_record(seq, items, [1, 0]) for seq, items in zip(seqs, [[1, 8], [7, 8], [7, 8]])]
    report, _ = evaluate_natural(manifest, popularity={1: 2, 2: 2}, content_reference=reference)
    assert report["metrics_by_content_recall"]["behavior_rescued"]["HR@10"] == 1
    assert report["metrics_by_content_recall"]["missed_by_both"]["HR@10"] == 0
    assert report["metrics_by_train_frequency"]["1-10"]["n_users"] == 2
