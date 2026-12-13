"""WS8 protocol C: metrics (AUC, GAUC, XAUC, NDCG, top-K lists), fusion and Pareto fronts, and the
multi-task models on a synthetic prepared dataset."""
import numpy as np
import pandas as pd
import pytest
import torch
from sklearn.metrics import roc_auc_score

from mmrr.v3.feedback import fusion as FU
from mmrr.v3.feedback import kr_metrics as KM
from mmrr.v3.feedback import kuairand_mt as KMT
from mmrr.v3.feedback import settings


def test_gauc_matches_per_user_sklearn():
    rng = np.random.default_rng(0)
    users = np.repeat(np.arange(30), 12)
    y = rng.integers(0, 2, len(users))
    y[users == 0] = 0                                                            # one-class user is skipped
    s = rng.normal(size=len(users)) + y
    expected, weights = [], []
    for u in range(30):
        m = users == u
        if 0 < y[m].sum() < m.sum():
            expected.append(roc_auc_score(y[m], s[m]))
            weights.append(m.sum())
    assert KM.gauc(y, s, users) == pytest.approx(np.average(expected, weights=weights))
    assert KM.auc(y, s) == pytest.approx(roc_auc_score(y, s))
    assert KM.auc(np.zeros(4), np.arange(4)) is None


def test_xauc_extremes():
    rng = np.random.default_rng(1)
    users = np.repeat(np.arange(50), 8)
    actual = rng.random(len(users)) * 100
    assert KM.xauc(actual, actual * 2, users) == pytest.approx(1.0)
    assert KM.xauc(actual, -actual, users) == pytest.approx(0.0)
    assert KM.xauc(actual, np.zeros_like(actual), users) == pytest.approx(0.5)


def test_ndcg_and_topk_lists():
    users = np.array(["a"] * 4 + ["b"] * 3 + ["c"] * 2)
    rel = np.array([0, 1, 0, 1, 0, 0, 0, 1, 0])
    scores = np.array([4, 3, 2, 1, 3, 2, 1, 2, 1], dtype=float)
    item = np.arange(9)
    nd = KM.ndcg_lists(rel, scores, users, item, k=10)
    ideal = 1 + 1 / np.log2(3)
    assert nd.loc[KM.group_ids(users)[0]] == pytest.approx((1 / np.log2(3) + 1 / np.log2(5)) / ideal)
    assert len(nd) == 2                                                          # list b has no relevant item
    top = KM.topk_lists({"rel": rel}, scores, users, item, k=2, min_size=3)
    assert len(top) == 2                                                         # list c is too short
    assert sorted(top["rel"].tolist()) == [0.0, 0.5]
    boot = KM.bootstrap_lists(np.array([0.1, 0.2, 0.3, 0.2]), samples=200)
    assert boot["ci_low"] > 0 and boot["significant"]


def _frame(rng, n_users=40, per=24):
    users = np.repeat([f"u{i}" for i in range(n_users)], per)
    n = len(users)
    lv = rng.integers(0, 2, n)
    return pd.DataFrame({"user": users, "item_id": np.arange(n), "long_view": lv,
                         "like": (rng.random(n) < 0.1).astype(int), "hate": (rng.random(n) < 0.05).astype(int),
                         "click": np.maximum(lv, rng.integers(0, 2, n)), "watch_pct": rng.random(n),
                         "play_time_ms": rng.random(n) * 30_000,
                         "p_click": rng.random(n), "p_long_view": 0.5 * lv + 0.5 * rng.random(n),
                         "p_like": rng.random(n), "p_hate": rng.random(n), "p_watch": rng.random(n)})


def test_fusion_grid_and_pareto():
    rng = np.random.default_rng(2)
    frame = _frame(rng)
    parts = FU.transform(frame, "rank")
    assert parts["long_view"].min() > 0 and parts["long_view"].max() == 1.0
    grid = {"long_view": [0.0, 1.0], "like": [0.0, 0.5], "watch": [0.0, 1.0], "hate": [0.0, -1.0]}
    table = FU.grid_search(frame, grid, "rank", 5, 10, {"init": {"long_view": 1.0, "like": 0.5, "watch": 1.0,
                                                                  "hate": -2.0}})
    assert len(table) == 15 + 1                                                  # all-zero vector skipped
    lv_only = table[(table["w_long_view"] == 1) & (table[["w_like", "w_watch", "w_hate"]] == 0).all(axis=1)]
    lv_rand = table[(table["w_long_view"] == 0) & (table["w_like"] == 0.5) &
                    (table[["w_watch", "w_hate"]] == 0).all(axis=1)]
    assert float(lv_only["long_view"].iloc[0]) > float(lv_rand["long_view"].iloc[0])  # p_long_view is informative
    toy = pd.DataFrame({"long_view": [1, 2, 3, 1], "like": [3, 2, 1, 1], "watch_pct": [0, 0, 0, 0],
                        "hate": [0, 0, 0, 1]})
    assert FU.pareto_front(toy).tolist() == [True, True, True, False]
    svg = FU.svg_scatter(table, "long_view", "like", FU.pareto_2d(table, "long_view", "like"), "t")
    assert svg.startswith("<svg") and "polyline" in svg


def _prepared(rng, n=600, n_users=30, n_items=50, hist=6):
    rows = {}
    for split in ("train", "val", "test"):
        users = rng.integers(1, n_users + 1, n)
        items = rng.integers(2, n_items + 2, n)
        h = rng.integers(0, n_items + 2, (n, hist)).astype(np.int32)
        h[:, :2] = 0
        click = (rng.random(n) < 0.4).astype(np.float32)
        watch = rng.random(n).astype(np.float32)
        watch[:5] = np.nan
        rows[split] = {"query_id": np.array([f"{split}{i}" for i in range(n)]),
                       "user_raw": users.astype(str), "item_raw": items, "date": np.full(n, 20220501),
                       "user": users, "item": items, "tab": rng.integers(0, 33, n), "hour": rng.integers(1, 25, n),
                       "age_bucket": rng.integers(0, 16, n), "duration_bucket": rng.integers(0, 11, n), "hist": h,
                       "click": click, "long_view": click * (rng.random(n) < 0.6), "like": (rng.random(n) < 0.05)
                       .astype(np.float32), "hate": (rng.random(n) < 0.02).astype(np.float32), "watch": watch,
                       "play_time_ms": rng.random(n) * 20_000, "duration_ms": rng.random(n) * 30_000}
    quantiles = [np.sort(rng.random(50) * 20_000) for _ in range(10)]
    return KMT.Prepared(rows, rng.integers(0, 3, (n_users + 1, len(KMT.USER_FIELDS))),
                        rng.integers(0, 4, (n_items + 2, len(KMT.ITEM_FIELDS))), [3] * len(KMT.USER_FIELDS),
                        [4] * len(KMT.ITEM_FIELDS), [33, 25, 16, 12], n_users, n_items + 2, quantiles,
                        np.linspace(0, 30_000, 11), {})


@pytest.mark.parametrize("arch", ["shared_bottom", "mmoe", "ple", "rankmixer"])
def test_multitask_models_train_and_predict(arch):
    rng = np.random.default_rng(3)
    prep = _prepared(rng)
    cfg = settings.load()["kuairand"]
    cfg.update({"arch": arch, "emb_dim": 4, "expert_hidden": [16], "tower_hidden": [8], "max_epochs": 1,
                "batch_size": 128, "experts": 3, "shared_experts": 1})
    torch.set_num_threads(1)
    model, state = KMT.fit(prep, cfg, seed=1, log=lambda m: None)
    assert state["status"] == "done" and state["best_epoch"] == 1
    preds = KMT.predict(model, prep.rows["val"])
    assert set(preds) == set(cfg["tasks"])
    for values in preds.values():
        assert values.shape == (600,) and (values >= 0).all() and (values <= 1).all()
    metrics = KMT.evaluate(prep, prep.rows["val"], preds)
    assert 0 <= metrics["AUC_click"] <= 1 and 0 <= metrics["XAUC_watch"] <= 1
    frame = KMT.prediction_frame(prep, "val", preds)
    assert {"p_click", "p_watch", "p_watch_ms", "long_view"} <= set(frame.columns)
    assert np.isfinite(frame["p_watch_ms"]).all()


def test_watch_ms_is_monotone_within_bucket():
    rng = np.random.default_rng(4)
    prep = _prepared(rng)
    arrays = {"duration_bucket": np.full(5, 3)}
    out = KMT.watch_ms(prep, arrays, np.array([0.0, 0.25, 0.5, 0.75, 1.0]))
    assert np.all(np.diff(out) >= 0)
    assert out[0] == pytest.approx(prep.bucket_quantiles[2][0]) and out[-1] == pytest.approx(prep.bucket_quantiles[2][-1])
