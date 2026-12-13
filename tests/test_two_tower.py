import math
from pathlib import Path

import numpy as np
import pytest

torch = pytest.importorskip("torch")

from mmrr import paths
from mmrr.artifacts import verified_sidecar
from mmrr.data.prefixes import training_prefixes
from mmrr.data.schema import Sequence
from mmrr.eval.experiment import evaluate_natural
from mmrr.io import read_jsonl
from mmrr.models.two_tower import in_batch_loss
from mmrr.retrieval_v2 import CandidateSearch, export_v2_candidates, merge_routes
from mmrr.tower import TowerCatalog, TowerSearch, export_video_embeddings, fit_two_tower
from mmrr.v2_config import load_config


def test_user_folds_keep_order_and_repeated_targets():
    events = [("u1", [5, 3, 5, 9]), ("u2", [8, 7]), ("u3", [3, 9])]
    prefixes = list(training_prefixes(events, 2, 2025, 2))
    assert [(p.query_id, p.history, p.target) for p in prefixes[:3]] == [
        ("u1__1", [5], 3), ("u1__2", [5, 3], 5), ("u1__3", [3, 5], 9),
    ]
    assert len({p.fold for p in prefixes[:3]}) == 1
    assert {p.user: p.fold for p in prefixes} == {
        p.user: p.fold for p in training_prefixes(events[::-1], 2, 2025, 2)
    }


def test_in_batch_loss_masks_known_items_and_collapses_duplicate_targets():
    users = torch.zeros(3, 2, requires_grad=True)
    videos = torch.eye(2)
    targets = torch.tensor([2, 2, 7])
    known = torch.tensor([[2, 7], [0, 2], [0, 7]])
    loss = in_batch_loss(users, videos, targets, known, 1.0)
    assert loss.item() == pytest.approx(2 * math.log(2) / 3)
    loss.backward()
    assert torch.isfinite(users.grad).all()
    assert users.grad[0].eq(0).all()


def test_merge_filters_old_and_unknown_items_and_breaks_ties_by_id():
    candidates, scores, _, ranks, fill = merge_routes(
        [8], {"clip": {8: 3., 999: 2., 5: 1.}, "two_tower": {2: 9.}}, {2, 5, 8, 11}, [8, 11],
        3, {"clip": 1, "two_tower": 1}, 60,
    )
    assert candidates == [2, 5, 11]
    assert scores == pytest.approx([1 / 61, 1 / 61, 0])
    assert ranks == {"clip": {5: 1}, "two_tower": {2: 1}}
    assert fill == [11]
    candidates, scores, routes, _, _ = merge_routes(
        [], {"two_tower": {5: 0.8, 2: -0.5}}, {2, 5}, [], 2, {"two_tower": 1}, 60,
    )
    assert candidates == [5, 2]
    assert scores == pytest.approx([1 / 61, 1 / 62])
    assert routes["two_tower"] == {5: 0.8, 2: -0.5}


def test_checkpoint_export_and_natural_retrieval_on_cpu(tmp_path, monkeypatch):
    dataset = tmp_path / "microlens"
    dataset.mkdir()
    (dataset / "train.tsv").write_text("a\t0 10 31 45\nb\t10 0 31\nc\t0 31 10\n", encoding="utf-8")
    (dataset / "val.tsv").write_text("x\t0 10 72\ny\t0 10 0\n", encoding="utf-8")
    (dataset / "Microlens_titles.csv").write_text("item,title\n0,zero\n10,ten\n72,cold\n", encoding="utf-8")
    monkeypatch.setattr(paths, "DATA_ROOT", tmp_path)
    cache = tmp_path / "clip"
    cache.mkdir()
    ids = np.array([0, 10, 31, 45, 72, 99])
    text = np.eye(len(ids), 512, dtype=np.float32)
    covers = np.zeros_like(text)
    covers[2, 5] = 1
    for name, values in {"item_ids": ids, "item_text": text, "item_img": covers,
                         "item_has_img": np.array([0, 0, 1, 0, 0, 0], dtype=bool)}.items():
        np.save(cache / f"{name}.npy", values)
    config = load_config(Path(__file__).resolve().parents[1] / "configs" / "v2" / "e1.json")
    config["folds"] = 2
    config["model"]["width"] = 8
    config["training"].update(epochs=1, batch_size=8)
    checkpoint, embeddings = tmp_path / "tower", tmp_path / "embeddings"
    fit_two_tower("microlens", cache, checkpoint, config, threads=1, device="cpu")
    export_video_embeddings("microlens", cache, checkpoint, embeddings, batch_size=3, threads=1)
    catalog = TowerCatalog.load("microlens", cache)
    search = TowerSearch("microlens", catalog, checkpoint, embeddings)
    assert search.eligible.tolist() == [True, True, True, True, True, False]
    assert catalog.mask.tolist() == [[True, False], [True, False], [False, True],
                                     [False, False], [True, False], [False, False]]
    routes = list(search.retrieve([[0, 10], [999], []], 6))
    assert set(routes[0]) == {31, 45, 72}
    assert routes[1:] == [{}, {}]
    features = search.score_candidates(torch.tensor([[-1, 0, 1]]), torch.tensor([[3, 2, 4, 5]]))
    np.testing.assert_allclose(features[0, :3], [routes[0][item] for item in (45, 31, 72)], atol=1e-6)
    assert np.isnan(features[0, 3])
    fallback = CandidateSearch(catalog, {"u": [31, 10]}, search, "hybrid-two-tower", config["retrieval"])
    assert next(fallback.records([Sequence("q", [999], 31)], 3))["candidates"] == [10, 31]

    output = tmp_path / "candidates.jsonl"
    export_v2_candidates("microlens", "val", cache, output, config, method="hybrid-two-tower", k=5,
                         batch_size=2, max_users=None, checkpoint=checkpoint, embeddings=embeddings,
                         benchmark_users=1, threads=1)
    meta = verified_sidecar(output, "manifest_sha256")
    rows = list(read_jsonl(output))
    assert meta["queries_below_budget"] == 2
    assert meta["target_in_history"] == 1
    assert all(len(values) == len(row["candidates"]) for row in rows for values in row["route_ranks"].values())
    summary, _ = evaluate_natural(rows, candidate_budget=5)
    assert summary["candidate_recall"] == 0.5
    with (embeddings / "eligible.npy").open("ab") as stream:
        stream.write(b"tampered")
    with pytest.raises(ValueError, match="does not match"):
        TowerSearch("microlens", catalog, checkpoint, embeddings)
