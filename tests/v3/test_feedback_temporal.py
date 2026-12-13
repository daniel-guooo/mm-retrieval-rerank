"""WS8 protocol B streaming simulation on a synthetic stream: graph / popularity decay, time-aware user
model, vocabulary growth, ranking, and the next-day (no peeking) property of the modes."""
import numpy as np
import pandas as pd
import pytest
import torch

from mmrr.artifacts import save_json
from mmrr.v3.data import temporal
from mmrr.v3.feedback import settings
from mmrr.v3.feedback import temporal_sim as T
from mmrr.v3.feedback.graph import BehaviorGraph, DecayedPopularity, decay_factor
from mmrr.v3.feedback.stream import eval_queries, load_stream
from mmrr.v3.feedback.temporal_model import StreamUserModel, TimeAwareUserModel, time_buckets
from mmrr.v3.user_model.data import UNKNOWN, Catalog, ItemInputs
from mmrr.v3.user_model.model import ItemEncoder

DAY = 86_400_000


# ---------------------------------------------------------------- graph and popularity

def test_decay_factor():
    assert decay_factor(0, 3.0) == 1.0
    assert decay_factor(3 * DAY, 3.0) == pytest.approx(0.5)
    assert decay_factor(10 * DAY, 0.0) == 1.0          # no decay


@pytest.mark.parametrize("half_life", [0.0, 2.0])
def test_graph_incremental_equals_one_shot(half_life):
    seq = [np.array([0, 1, 2, 3, 4]), np.array([2, 3, 0])]
    ts = [np.array([0, 1, 2, 3, 4]) * DAY, np.array([1, 2, 5]) * DAY]
    one = BehaviorGraph(5, 2, half_life, 3)
    one.update(seq, ts, [0, 0], 6 * DAY)
    inc = BehaviorGraph(5, 2, half_life, 3)
    cut = [4, 2]                                                                # events up to day 3 first
    inc.update([s[:c] for s, c in zip(seq, cut)], [t[:c] for t, c in zip(ts, cut)], [0, 0], 3 * DAY)
    inc.update(seq, ts, cut, 6 * DAY)                                           # then the rest, with context
    assert np.allclose(one.weights.toarray(), inc.weights.toarray())
    w = one.weights.toarray()
    assert w[0, 1] > 0 and w[0, 2] > 0 and w[0, 3] == 0                         # window 2
    assert w[1, 0] == 0                                                         # directed


def test_graph_scores_use_recent_history_and_normalise():
    g = BehaviorGraph(4, 1, 0.0, 1)
    g.update([np.array([0, 1]), np.array([0, 2]), np.array([3, 2])], [np.arange(2)] * 3, [0, 0, 0], 10)
    s = g.scores([[3, 0], [-1]])
    assert s.shape == (2, 4)
    assert s[0, 1] > 0 and s[0, 2] > 0 and s[0, 0] == 0                          # only the last item (0) counts
    assert not s[1].any()


def test_popularity_incremental_equals_one_shot():
    idx, ts = np.array([0, 1, 1, 2, -1]), np.array([0, 1, 2, 3, 3]) * DAY
    one = DecayedPopularity(3, 1.5)
    one.update(idx, ts, 4 * DAY)
    inc = DecayedPopularity(3, 1.5)
    inc.update(idx[:2], ts[:2], 1 * DAY)
    inc.update(idx[2:], ts[2:], 4 * DAY)
    assert np.allclose(one.counts, inc.counts)
    with pytest.raises(ValueError):
        inc.update(idx[:1], ts[:1], 2 * DAY)                                     # time goes backwards


# ---------------------------------------------------------------- user model pieces

def test_time_buckets():
    b = time_buckets(torch.tensor([[0, 60_000, 3_600_000]]), 24)
    assert b[0].tolist() == [[0, 1, 5], [1, 0, 5], [5, 5, 0]]


def test_time_bias_starts_neutral_and_eval_has_no_nan():
    torch.manual_seed(0)
    enc = ItemEncoder(12, 16, use_id=True, id_index=torch.arange(12), content=torch.randn(12, 4), codes=None,
                      codebook_size=0)
    model = TimeAwareUserModel(enc, width=16, layers=2, heads=4, ffn_mult=2, dropout=0.0, max_len=8,
                               time_bias=True, n_time_buckets=24)
    tokens = torch.randint(2, 12, (3, 5))
    times = torch.cumsum(torch.randint(1, 10 ** 8, (3, 5)), 1)
    table = enc()
    with_time = model.hidden(tokens, table, times)
    without = model.hidden(tokens, table, None)
    assert torch.allclose(with_time, without, atol=1e-5)                        # zero-initialised bias
    with torch.no_grad():
        model.rel_time.weight.normal_()
        model.eval()
        out = model.hidden(tokens, table, times)
    assert torch.isfinite(out).all()
    # a causal model: changing the last item's time does not change earlier positions
    later = times.clone()
    later[:, -1] += 10 ** 10
    with torch.no_grad():
        out2 = model.hidden(tokens, table, later)
    assert torch.allclose(out[:, :-1], out2[:, :-1], atol=1e-5)


def _model_cfg(**kw):
    cfg = settings.load()["temporal"]
    cfg.update({"width": 16, "layers": 1, "heads": 2, "ffn_mult": 2, "max_epochs": 1, "batch_targets": 64,
                "lr_decay_epochs": 1, "patience": 1, "bf16": False, "id_min_freq": 2, "history_len": 10,
                "graph_half_life_days": 2.0, "pop_half_life_days": 1.0, "fusion_graph_weights": [0.0, 0.5],
                "fusion_pop_weights": [0.0, 0.3], "bootstrap_samples": 50})
    cfg.update(kw)
    return cfg


def test_grow_vocabulary_copies_unknown_row():
    catalog = Catalog(np.arange(10, 20))
    content = np.random.default_rng(0).normal(size=(catalog.n_rows, 4)).astype(np.float32)
    um = StreamUserModel(_model_cfg(), ItemInputs(catalog, content, None, 0), seed=1)
    um.count([10, 10, 11])
    assert um.grow_vocabulary() == 1                                             # item 10 reached id_min_freq 2
    enc = um.model.encoder
    row = int(catalog.rows([10])[0])
    assert int(enc.id_index[row]) == row and int(enc.id_index[row + 1]) == UNKNOWN
    assert torch.allclose(enc.id_emb.weight[row], enc.id_emb.weight[UNKNOWN])
    assert um.grow_vocabulary() == 0


def test_fast_ranker_matches_exact_ties():
    scores = torch.tensor([[1.0, 3.0, 3.0, 0.0], [2.0, 2.0, 2.0, 5.0]])
    target = torch.tensor([2, 1])
    exact = T._ranks(scores, target)
    assert exact.tolist() == [2, 3]                                              # ties broken by index
    assert T._FastRanker(scores.shape, target)(scores).tolist() == exact.tolist()


# ---------------------------------------------------------------- synthetic stream end to end

N_ITEMS = 40


@pytest.fixture(scope="module")
def world(tmp_path_factory):
    root = tmp_path_factory.mktemp("tsim")
    rng = np.random.default_rng(0)
    base = pd.Timestamp("2022-08-01", tz="Asia/Shanghai").value // 10 ** 6
    rows = []
    for u in range(60):
        n = int(rng.integers(4, 9))
        days = np.sort(rng.integers(0, 12, size=n))
        start = int(rng.integers(0, N_ITEMS))
        items = [(start + 2 * k + d) % N_ITEMS + 100 for k, d in enumerate(days)]
        items = list(dict.fromkeys(items))
        for pos, (item, d) in enumerate(zip(items, days)):
            ts = base + int(d) * DAY + int(rng.integers(0, DAY - 1000)) + pos
            rows.append((str(u), pos, item, ts))
    frame = pd.DataFrame(rows, columns=["hanorec_user", "position", "item_id", "timestamp"])
    frame = frame.sort_values(["hanorec_user", "timestamp"])
    frame["position"] = frame.groupby("hanorec_user").cumcount()
    frame["day"] = pd.to_datetime(frame["timestamp"] + 8 * 3_600_000, unit="ms").dt.strftime("%Y%m%d").astype(int)
    frame["split"] = "train"
    cfg = {"tz_offset_hours": 8, "temporal": {"val_quantile": 0.6, "test_quantile": 0.8, "history_len": 10,
                                              "folds": 5, "seed": 2025}}
    tables, inter, days, stats = temporal.build(frame.reset_index(drop=True), cfg)
    tdir = root / "temporal"
    tdir.mkdir()
    inter.to_parquet(tdir / "interactions.parquet", index=False)
    days.to_parquet(tdir / "days.parquet", index=False)
    for split, table in tables.items():
        table.to_parquet(tdir / f"queries_{split}.parquet", index=False)
    save_json(tdir / "meta.json", {"history_len": 10, **stats})
    clip = root / "clip"
    clip.mkdir()
    ids = np.arange(100, 100 + N_ITEMS + 2, dtype=np.int64)                      # two never-seen catalog items
    np.save(clip / "item_ids.npy", ids)
    np.save(clip / "item_text.npy", rng.normal(size=(len(ids), 6)).astype(np.float32))
    np.save(clip / "item_img.npy", rng.normal(size=(len(ids), 6)).astype(np.float32))
    np.save(clip / "item_has_img.npy", np.ones(len(ids), dtype=bool))
    return {"root": root, "temporal": tdir, "clip": clip}


def test_stream_units_and_flags(world):
    stream = load_stream(world["temporal"])
    assert stream.units and all(a.end_ms < b.start_ms for a, b in zip(stream.units, stream.units[1:]))
    q = eval_queries(world["temporal"], stream, 10)
    assert set(q["split"]) <= {"val", "test"}
    for _, row in q.iterrows():
        assert all(t < row["timestamp"] for t in row["history_times"])
        first = stream.first_unit[int(row["target"])]
        assert row["target_new_day"] == (first == row["unit"])
        assert row["target_new"] == (int(row["target"]) not in stream.train_items)
    seqs, times, _ = stream.sequences_before(1)
    assert max(int(t[-1]) for t in times) < stream.units[1].start_ms


def test_simulation_modes(world, tmp_path):
    cfg = _model_cfg(retrain_units=[str(T.load_context(_model_cfg(), world["temporal"], tmp_path,
                                                       world["clip"]).stream.units[1].day)])
    ctx = T.load_context(cfg, world["temporal"], tmp_path, world["clip"])
    state = T.base_state(ctx, seed=3, threads=1, log=lambda m: None)
    assert state["best_epoch"] == 1 and T.base_state(ctx, seed=3)["best_epoch"] == 1     # cached
    runs = {mode: T.simulate(ctx, mode, 3, ("val",), state, log=lambda m: None)
            for mode in ("static", "update_graph_pop", "incremental", "retrain")}
    n = ctx.catalog.n_items
    static = runs["static"]
    val_units = sorted(static["unit"].unique())
    assert len(static) == int((ctx.queries["split"] == "val").sum())
    for frame in runs.values():
        rank_cols = [c for c in frame.columns if c.startswith("rank_")]
        assert ((frame[rank_cols] >= 1) & (frame[rank_cols] <= n)).all().all()
    # next-day property: nothing has been learned before the first unit, so every mode agrees there
    first = val_units[0]
    for mode in ("update_graph_pop", "incremental"):
        a = static[static["unit"] == first].reset_index(drop=True)
        b = runs[mode][runs[mode]["unit"] == first].reset_index(drop=True)
        assert (a.filter(like="rank_") == b.filter(like="rank_")).all().all()
    assert set(runs["retrain"]["unit"]) == {ctx.stream.unit_by_name(cfg["retrain_units"][0]).index}
    summary = T.summarize(ctx, runs, ("val",))
    assert set(summary["modes"]) == {"static", "update_graph_pop", "incremental", "retrain"}
    assert "incremental_vs_static" in summary["comparisons"]
    pooled = summary["modes"]["incremental"]["pooled"]["val"]["final"]
    assert 0 <= pooled["HR@10"] <= 1 and pooled["n"] == len(static)
