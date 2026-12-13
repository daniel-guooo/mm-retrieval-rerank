"""WS5 pre-ranker: model shapes and masking, losses, fitting on a toy pool, top-k ordering, config."""
import numpy as np
import pytest
import torch

from mmrr.v3.prerank import run as pr
from mmrr.v3.prerank.data import PoolArrays, positions_of
from mmrr.v3.prerank.model import PreRanker, feature_dim, listwise_loss
from mmrr.v3.prerank.train import fit, recall_at, score_arrays, top_k

CFG = {"keep": 5, "distill_from": "none", "hidden": 16, "layers": 2, "dot_scale": 5.0, "epochs": 4,
       "batch_size": 32, "lr": 0.01, "weight_decay": 0.0, "max_train_queries": 0, "ce_weight": 1.0,
       "kl_weight": 1.0, "teacher_temperature": 1.0, "seed": 0}


def toy_pool(n=200, p=12, n_items=40, d=6, routes=2, seed=0) -> PoolArrays:
    """Targets carry route rank 1 on route 0, so a route-aware model must beat the dot product."""
    rng = np.random.default_rng(seed)
    emb = rng.normal(size=(n_items, d)).astype(np.float32)
    cand = np.stack([rng.choice(n_items, p, replace=False) for _ in range(n)])
    cand[:5, -2:] = -1                                        # padding
    target_index = rng.integers(0, p - 2, size=n)
    ranks = rng.integers(0, 50, size=(n, routes, p)).astype(np.int16) + 2
    ranks[np.arange(n), 0, target_index] = 1
    ranks[:, 1, :] = np.where(rng.random((n, p)) < 0.5, 0, ranks[:, 1, :])
    short = rng.normal(size=(n, d)).astype(np.float32)
    target_index[-10:] = -1                                   # some requests miss the target
    item_ids = np.where(cand >= 0, cand + 100, -1)
    target = np.where(target_index >= 0, item_ids[np.arange(n), np.maximum(target_index, 0)], 7)
    return PoolArrays(np.array([f"q{i}" for i in range(n)]), target, cand, item_ids, ranks, target_index, short,
                      None, emb, np.log1p(rng.integers(0, 30, n_items).astype(np.float32)), ["seq", "cf"])


def test_forward_shapes_and_mask():
    model = PreRanker(6, 2, hidden=8)
    assert feature_dim(6, 2) == 11
    short = torch.randn(3, 6)
    items = torch.randn(3, 4, 6)
    ranks = torch.tensor([[[1, 0, 3, 0], [0, 2, 0, 0]]] * 3, dtype=torch.int16)
    mask = torch.tensor([[True, True, True, False]] * 3)
    out = model(short, items, ranks, torch.zeros(3, 4), mask)
    assert out.shape == (3, 4) and torch.isinf(out[:, 3]).all() and torch.isfinite(out[:, :3]).all()


def test_listwise_loss_ce_and_kl():
    logits = torch.tensor([[2.0, 0.0, float("-inf")]])
    ce = listwise_loss(logits, torch.tensor([0]), None)
    assert ce.item() == pytest.approx(-torch.log_softmax(torch.tensor([2.0, 0.0]), 0)[0].item(), rel=1e-5)
    same = listwise_loss(logits, None, logits.clone(), ce_weight=0.0)
    assert same.item() == pytest.approx(0.0, abs=1e-6)
    diff = listwise_loss(logits, None, torch.tensor([[0.0, 2.0, 5.0]]), ce_weight=0.0)
    assert diff.item() > 0


def test_fit_learns_route_signal_and_top_k():
    train = [toy_pool(seed=s) for s in range(3)]
    val = toy_pool(seed=9)
    base = recall_at(score_arrays(PreRanker(6, 2, 16, 2, 5.0), val), val.target_index, (1,))["@1"]
    model, history = fit(train, CFG, val)
    assert len(history) == CFG["epochs"] and "val_recall" in history[-1]
    scores = score_arrays(model, val)
    assert np.isinf(scores[:5, -2:]).all()
    learnt = recall_at(scores, val.target_index, (1,))["@1"]
    assert learnt > max(base, 0.5)
    items, values = top_k(scores, val.item_ids, 5)
    assert all(len(set(r)) == len(r) == 5 for r in items)
    assert all(v == sorted(v, reverse=True) for v in values)
    assert all(-1 not in r for r in items)
    metrics = pr.ordering_metrics(val, scores)
    assert metrics["pool_recall"] == pytest.approx(0.95)
    assert metrics["retention@200"] == pytest.approx(1.0)


def test_cross_fit_never_trains_on_the_scored_fold():
    folds = [toy_pool(seed=s) for s in range(5)]
    seen = []
    import mmrr.v3.prerank.train as tr

    original = tr.tensors

    def spy(data, index, teacher=None):
        seen.append(id(data))
        return original(data, index, teacher)

    tr.tensors = spy
    try:
        fit([folds[j] for j in range(5) if j != 2], {**CFG, "epochs": 1})
    finally:
        tr.tensors = original
    assert id(folds[2]) not in set(seen)


def test_user_model_teacher_and_positions():
    pool = toy_pool()
    teacher = pr.teacher_scores(pool, "user_model")
    assert teacher.shape == pool.candidates.shape and np.isinf(teacher[:5, -2:]).all()
    assert pr.teacher_scores(pool, "none") is None
    catalog = np.array([1, 4, 9])
    assert positions_of(np.array([[4, 2, -1, 9]]), catalog).tolist() == [[1, -1, -1, 2]]


def test_prerank_config_loads():
    cfg = pr.load_settings()
    assert cfg["keep"] == 200 and cfg["hidden"] == 64 and cfg["layers"] == 2
    with pytest.raises(ValueError):
        pr.load_settings({"distill_from": "teacher?"})


def test_model_save_load_roundtrip(tmp_path):
    model = PreRanker(6, 2, 16, 2)
    pr.save_model(model, tmp_path / "m.pt", CFG, ["seq", "cf"], None, [])
    loaded, blob = pr.load_model(tmp_path / "m.pt")
    assert blob["routes"] == ["seq", "cf"]
    pool = toy_pool()
    assert np.allclose(score_arrays(model, pool), score_arrays(loaded, pool), equal_nan=True)


def test_serving_scorer_aligns_with_pool_items():
    from mmrr.v3.prerank.serving import PreRankScorer
    from mmrr.v3.retrieval.base import merge_one

    rng = np.random.default_rng(0)
    item_ids = np.arange(10) * 2 + 1
    emb = rng.normal(size=(10, 6)).astype(np.float32)
    scorer = PreRankScorer(PreRanker(6, 2, 8), ["seq", "cf"], item_ids, emb, np.arange(10))
    pool = merge_one({"seq": [(1, 0.9), (3, 0.5), (5, 0.2)], "cf": [(7, 1.0), (999, 0.5)]}, {"seq": 3, "cf": 2}, 5)
    state = type("S", (), {"short": rng.normal(size=(1, 6)).astype(np.float32)})()
    scores = scorer.score(state, [pool])[0]
    assert scores.shape == (len(pool),) and np.isfinite(scores).all()
    unknown = pool.items.index(999)
    assert scores[unknown] == scores.min()
    from mmrr.v3.slate.types import Pool

    plain = Pool(pool.items, pool.route_scores, pool.route_ranks)
    assert np.allclose(scorer.score(state, [plain])[0], scores)


def test_load_teacher_aligns_rows_and_checks_candidates(tmp_path):
    data = toy_pool(n=20, p=12)
    rng = np.random.default_rng(3)
    order = rng.permutation(len(data))
    scores = rng.normal(size=(len(data), 12)).astype(np.float32)
    path = tmp_path / "scores.npz"
    np.savez(path, query_id=data.query_id[order], candidates=data.item_ids[order].astype(np.int64),
             scores=scores[order])
    got = pr.load_teacher(path, data)
    valid = data.item_ids >= 0
    assert np.allclose(got[valid], scores[valid]) and np.isinf(got[~valid]).all()
    bad = data.item_ids[order].astype(np.int64).copy()
    bad[0, 0] += 1
    np.savez(path, query_id=data.query_id[order], candidates=bad, scores=scores[order])
    with pytest.raises(ValueError):
        pr.load_teacher(path, data)
    np.savez(path, query_id=data.query_id[order][1:], scores=scores[order][1:])      # train format, one missing
    with pytest.raises(ValueError):
        pr.load_teacher(path, data)


def test_ranker_metrics_retention():
    data = toy_pool(n=50, p=12)
    rng = np.random.default_rng(4)
    ranker = rng.normal(size=(50, 12)).astype(np.float32)
    ranker[np.arange(50), np.maximum(data.target_index, 0)] += 3.0      # ranker likes the target
    same = pr.ranker_metrics(data, ranker, ranker, keep=5, k=3)
    assert same["prerank"]["hit_retention"] == 1.0 and same["prerank"]["item_retention"] == 1.0
    assert same["prerank"]["HR@k_after_cut"] == same["HR@k_full_pool"] > 0.5
    worst = pr.ranker_metrics(data, -ranker, ranker, keep=5, k=3)      # pre-rank keeps the ranker's bottom 5
    assert worst["prerank"]["hit_retention"] < 0.2 and worst["prerank"]["item_retention"] < 0.2
