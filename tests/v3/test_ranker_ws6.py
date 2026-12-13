"""WS6 ranker: features, sampling, model, loss, training and scoring on a synthetic catalog."""
from __future__ import annotations

import json

import numpy as np
import pandas as pd
import pytest
import torch
import torch.nn.functional as tF
from scipy import sparse

from mmrr.artifacts import sha256
from mmrr.v3.ranker import features as F
from mmrr.v3.ranker import settings
from mmrr.v3.ranker.groups import ShardWriter, build_arrays, load_groups, query_rng, sample_pick
from mmrr.v3.ranker.model import RankerNet, RankMixerBlock, group_loss
from mmrr.v3.ranker.train import fit, load_checkpoint, ranks_with_ties, to_rows

N_ITEMS, DIM = 120, 16


class FakeStore:
    """The ItemStore surface the ranker uses, over a synthetic 120-item catalog."""

    def __init__(self, seed=0):
        rng = np.random.default_rng(seed)
        self.item_ids = np.arange(10, 10 + N_ITEMS, dtype=np.int64)
        base = rng.normal(size=(N_ITEMS, DIM)).astype(np.float32)
        self._vectors = {None: base / np.linalg.norm(base, axis=1, keepdims=True)}
        for k in range(5):
            q, _ = np.linalg.qr(rng.normal(size=(DIM, DIM)))
            noisy = self._vectors[None] @ q.astype(np.float32) + 0.01 * rng.normal(size=(N_ITEMS, DIM)).astype(np.float32)
            self._vectors[k] = noisy / np.linalg.norm(noisy, axis=1, keepdims=True)
        self._codes = {k: rng.integers(0, 4, size=(N_ITEMS, 3)) for k in [None, *range(5)]}
        self.table = pd.DataFrame({"item_id": self.item_ids, "category_id": rng.integers(0, 5, N_ITEMS),
                                   "train_freq": rng.integers(0, 200, N_ITEMS)})
        for k in range(5):
            self.table[f"train_freq_fold{k}"] = rng.integers(0, 150, N_ITEMS)
        self._bow = sparse.csr_matrix((rng.random((N_ITEMS, 12)) < 0.2).astype(np.float32))

    def vectors(self, name, fold=None):
        return self._vectors[fold]

    def semantic_ids(self, name="aligned_v1", fold=None):
        return self._codes[fold]

    def train_freq(self, fold=None):
        return self.table["train_freq" if fold is None else f"train_freq_fold{fold}"].to_numpy()

    def hashtag_bow(self):
        return self._bow.copy()

    def clip_vectors(self, item_ids):
        rng = np.random.default_rng(7)
        text, cover = rng.normal(size=(2, len(item_ids), 8)).astype(np.float32)
        return text / np.linalg.norm(text, axis=1, keepdims=True), cover / np.linalg.norm(cover, axis=1, keepdims=True)


class FakeBehavior:
    def __init__(self):
        self.edges = {"transition": {10: {11: 4.0, 12: 1.0}}}
        self.normalizers = {10: 2.0, 11: 1.0, 12: 1.0}


def pool_row(rng, user, history, size=40):
    candidates = [int(i) for i in rng.permutation(np.arange(10, 10 + N_ITEMS)) if i not in history][:size]
    ranks = {r: [i + 1 if rng.random() < 0.5 else None for i in range(size)] for r in settings.V2_ROUTES}
    scores = {r: [None if v is None else float(rng.random()) for v in ranks[r]] for r in settings.V2_ROUTES}
    return {"query_id": f"{user}__{len(history)}", "user": user, "history": history, "candidates": candidates,
            "scores": sorted(rng.random(size).tolist(), reverse=True), "route_ranks": ranks,
            "route_scores": scores}


def test_procrustes_recovers_rotation():
    rng = np.random.default_rng(1)
    target = rng.normal(size=(200, 8)).astype(np.float32)
    q, _ = np.linalg.qr(rng.normal(size=(8, 8)))
    source = target @ q.T.astype(np.float32)
    assert np.allclose(source @ F.procrustes(source, target), target, atol=1e-4)


def test_item_side_rows_and_rotation():
    store = FakeStore()
    side = F.ItemSide.from_store(store, 2)
    assert side.n_rows == N_ITEMS + 2
    assert side.rows([-1, 10, 11, 999]).tolist() == [0, 2, 3, 1]
    assert np.allclose(side.aligned_input[2:], store.vectors("x", None), atol=0.05)  # rotated onto full
    assert (side.codes[:2] == -1).all() and side.freq[:2].sum() == 0
    assert to_rows(store.item_ids, np.array([[-1, 10, 129, 500]])).tolist() == [[0, 2, 121, 1]]


def test_sample_pick_is_deterministic_and_contains_target():
    pick, t = sample_pick(400, 250, 200, 150, query_rng(2025, "u1__3"))
    again, _ = sample_pick(400, 250, 200, 150, query_rng(2025, "u1__3"))
    assert len(pick) == 200 and pick[t] == 250 and np.array_equal(pick, again)
    assert np.all(np.diff(pick) > 0) and set(range(150)) <= set(pick.tolist())
    small, t2 = sample_pick(30, 0, 200, 150, query_rng(1, "x"))
    assert len(small) == 30 and small[t2] == 0


def test_candidate_features_values():
    store = FakeStore()
    side = F.ItemSide.from_store(store, None)
    rng = np.random.default_rng(3)
    rows = [pool_row(rng, "u1", [10, 13, 14]), pool_row(rng, "u2", [15])]
    rows[0]["candidates"][0] = 11  # transition 10 -> 11 from the newest history item? newest is 14
    rows[0]["history"] = [13, 14, 10]
    picks = [np.arange(40)] * 2
    arrays = build_arrays(rows, picks, [0, 5], side, FakeBehavior(), F.ContentUserModel(side),
                          [r["history"] for r in rows], [3, 1], 0, [True, False], 50, 40)
    feats = arrays["features"]
    assert feats.shape == (2, 40, len(settings.FEATURES)) and np.isfinite(feats).all()
    f = settings.FEATURE_INDEX
    assert feats[0, 0, f["last_transition"]] == pytest.approx(4.0 / 2.0)
    assert np.all((feats[..., f["um_rank_pct"]] >= 0) & (feats[..., f["um_rank_pct"]] < 1))
    # hashtag jaccard against a direct computation
    bow = store.hashtag_bow().toarray() > 0
    hist = bow[[i - 10 for i in rows[0]["history"]]].any(axis=0)
    cand = bow[rows[0]["candidates"][3] - 10]
    union = (hist | cand).sum()
    assert feats[0, 3, f["hashtag_jaccard"]] == pytest.approx((hist & cand).sum() / union if union else 0.0)
    assert arrays["history"][1].tolist()[-2:] == [-1, 15]
    assert feats[0, :, f["pool_rank_log"]][0] == pytest.approx(np.log1p(1))


def test_rankmixer_mix_is_a_permutation():
    block = RankMixerBlock(8, 64, 2, 0.0)
    x = torch.randn(3, 5, 8, 64)
    mixed = block.mix(x)
    assert mixed.shape == x.shape
    assert torch.allclose(block.mix(mixed), x)  # the transpose is an involution when T == heads
    assert torch.equal(mixed.flatten(2).sort(-1).values, x.flatten(2).sort(-1).values)  # values only move
    assert torch.equal(mixed[0, 0, 1, :8], x[0, 0, 0, 8:16])  # token 1 = head 1 of every token


def test_group_loss_matches_cross_entropy_and_masks():
    logits = torch.randn(4, 6)
    target = torch.tensor([0, 2, 5, 1])
    everything = torch.ones(4, 6, dtype=torch.bool)
    assert torch.allclose(group_loss(logits, target, everything, 0.0), tF.cross_entropy(logits, target), atol=1e-6)
    masked = everything.clone()
    masked[:, 3] = False
    expected = tF.cross_entropy(logits.masked_fill(~masked, float("-inf")), target)
    assert torch.allclose(group_loss(logits, target, masked, 0.0), expected, atol=1e-6)
    assert group_loss(logits, target, everything, 2.0) > group_loss(logits, target, everything, 0.0)


def make_model(arch="rankmixer", item_id="random", content_input=True):
    store = FakeStore()
    content = torch.from_numpy(np.stack([F.ItemSide.from_store(store, k).aligned_input for k in [*range(5), None]]))
    n_features = len(settings.FEATURES)
    cfg = settings.load(overrides={"model": {"arch": arch, "item_id": item_id, "content_input": content_input}})
    return RankerNet(n_rows=N_ITEMS + 2, content=content, mean=torch.zeros(n_features), std=torch.ones(n_features),
                     groups=settings.GROUPS, features=settings.FEATURES, **{**cfg["model"], "dropout": 0.0})


@pytest.mark.parametrize("arch,item_id,content", [("rankmixer", "random", True), ("concat", "random", True),
                                                  ("rankmixer", "none", True), ("rankmixer", "random", False)])
def test_model_shapes_and_candidate_equivariance(arch, item_id, content):
    torch.manual_seed(0)
    model = make_model(arch, item_id, content).eval()
    history = torch.tensor([[0, 0, 5, 6, 7], [0, 0, 0, 0, 9]])
    candidates = torch.randint(2, N_ITEMS + 2, (2, 30))
    features = torch.randn(2, 30, len(settings.FEATURES))
    table = torch.tensor([0, 5])
    out = model(history, candidates, features, table)
    assert out.shape == (2, 30) and torch.isfinite(out).all()
    perm = torch.randperm(30)
    assert torch.allclose(model(history, candidates[:, perm], features[:, perm], table), out[:, perm], atol=1e-5)


def test_ranks_with_ties_break_by_item_id():
    logits = np.array([[1.0, 2.0, 2.0, 0.5]])
    items = np.array([[40, 30, 20, 10]])
    assert ranks_with_ties(logits, items, np.array([1])) == [2]   # item 20 ties and has the smaller id
    assert ranks_with_ties(logits, items, np.array([2])) == [1]
    assert ranks_with_ties(logits, items, np.array([-1])) == [None]


def write_groups(directory, store, rng, n_train=60, n_val=20, width=40):
    side = {k: F.ItemSide.from_store(store, k) for k in [*range(5), None]}
    universe = np.arange(10, 10 + N_ITEMS)
    for fold in range(2):
        writer = ShardWriter(directory, f"train_f{fold}", 10_000)
        rows, hists = [], []
        for i in range(n_train // 2):
            history = [int(v) for v in rng.choice(universe, size=rng.integers(1, 6), replace=False)]
            rows.append(pool_row(rng, f"u{fold}_{i}", history, width))
            hists.append(history)
        targets = [int(rng.integers(0, width)) for _ in rows]
        writer.add(build_arrays(rows, [np.arange(width)] * len(rows), targets, side[fold], None,
                                F.ContentUserModel(side[fold]), hists, [len(h) for h in hists], fold,
                                [True] * len(rows), 50, width))
        writer.flush()
    val = ShardWriter(directory, "val", 10_000)
    rows, hists = [], []
    for i in range(n_val):
        history = [int(v) for v in rng.choice(universe, size=4, replace=False)]
        rows.append(pool_row(rng, f"v{i}", history, width))
        hists.append(history)
    targets = [int(rng.integers(0, width)) if i % 2 == 0 else -1 for i in range(n_val)]
    val.add(build_arrays(rows, [np.arange(width)] * n_val, targets, side[None], None, F.ContentUserModel(side[None]),
                         hists, [4] * n_val, -1, [True] * n_val, 50, width))
    val.flush()
    files = sorted(p.name for p in directory.glob("shard_*.npz"))
    (directory / "meta.json").write_text(json.dumps({
        "features": list(settings.FEATURES), "groups": settings.GROUPS, "routes": list(settings.V2_ROUTES),
        "pool": "v2_top400", "history_len": 50,
        "files": {name: sha256(directory / name) for name in files}}), encoding="utf-8")


def test_fit_resume_and_checkpoint(tmp_path):
    store = FakeStore()
    groups = tmp_path / "groups"
    groups.mkdir()
    write_groups(groups, store, np.random.default_rng(5))
    meta, data = load_groups(groups, "train")
    assert data["features"].shape[1:] == (40, len(settings.FEATURES)) and len(data["query_id"]) == 60
    cfg = settings.load(overrides={"training": {"epochs": 2, "batch_groups": 16, "threads": 1, "patience": 5},
                                   "model": {"dropout": 0.0}})
    out = tmp_path / "run"
    first = fit(cfg, groups, out, max_epochs_now=1, store=store, log=lambda *_: None)
    assert first["epoch"] == 1 and not first["finished"]
    second = fit(cfg, groups, out, store=store, log=lambda *_: None)
    assert second["epoch"] == 2 and second["finished"] and len(second["history"]) == 2
    model, blob = load_checkpoint(out / "best.pt")
    assert blob["features"] == list(settings.FEATURES)
    assert "content" not in blob["state"] and blob["content_full"].shape == (N_ITEMS + 2, DIM)
    history = torch.tensor([[0, 0, 4, 5]])
    out_logits = model(history, torch.tensor([[2, 3, 9]]), torch.zeros(1, 3, len(settings.FEATURES)), torch.tensor([0]))
    assert out_logits.shape == (1, 3)


def test_scorer_interface_scores_in_pool_order(tmp_path):
    from mmrr.v3.ranker.scoring import RankerScorer

    store = FakeStore()
    groups = tmp_path / "groups"
    groups.mkdir()
    write_groups(groups, store, np.random.default_rng(6))
    cfg = settings.load(overrides={"training": {"epochs": 1, "batch_groups": 16, "threads": 1}})
    fit(cfg, groups, tmp_path / "run", store=store, log=lambda *_: None)

    class State:
        histories = [[10, 11, 12], [20]]

    class Pool:
        def __init__(self, items):
            self.items = items

    scorer = RankerScorer(tmp_path / "run" / "best.pt", store=store, behavior=FakeBehavior(),
                          user_model=None)
    pools = [Pool([30, 31, 32, 33]), Pool([40, 41])]
    scores = scorer.score(State(), pools)
    assert [len(s) for s in scores] == [4, 2]
    class One:
        histories = [[20]]

    alone = scorer.score(One(), [Pool([40, 41])])
    assert np.allclose(alone[0], scores[1], atol=1e-5)  # batching does not change scores


def test_config_validation():
    cfg = settings.load()
    assert cfg["candidates_per_group"] == 200 and cfg["coarse_top"] == 150
    with pytest.raises(ValueError):
        settings.load(overrides={"model": {"drop_groups": ["nope"]}})
    with pytest.raises(ValueError):
        settings.load(overrides={"coarse_top": 300})


def test_route_block_summary_and_ws5_layout():
    row = {"candidates": [5, 6, 7], "scores": [0.3, 0.2, 0.1],
           "route_ranks": {"seq": [1, None, 3], "cf": [None, None, 2]},
           "route_scores": {"seq": [0.9, None, 0.5], "cf": [None, None, 0.4]}}
    lay = settings.layout("ws5")
    block = F.route_block([row], [np.arange(3)], lay.routes)
    assert block.shape == (1, 3, len(F.route_names(lay.routes)))
    assert "pool_rank_log" not in lay.index and "pool_rank_log" in settings.FEATURE_INDEX
    assert block[0, :, 2].tolist() == [1.0, 0.0, 2.0]                     # routes that retrieved it
    assert block[0, :, 3] == pytest.approx(np.log1p([1, settings.MISSING_RANK, 2]))
    assert lay.groups["user"] == settings.GROUPS["user"] and "seq_hit" in lay.index


def test_old_shards_load_by_feature_name(tmp_path):
    groups = tmp_path / "groups"
    groups.mkdir()
    write_groups(groups, FakeStore(), np.random.default_rng(8))
    meta = json.loads((groups / "meta.json").read_text())
    keep = [n for n in settings.FEATURES if n not in ("routes_hit", "clip_text_max")]
    for name in meta["files"]:
        with np.load(groups / name) as z:
            arrays = {k: z[k] for k in z.files}
        arrays["features"] = arrays["features"][..., [settings.FEATURE_INDEX[n] for n in keep]]
        np.savez(groups / name, **arrays)
        meta["files"][name] = sha256(groups / name)
    meta["features"] = keep
    (groups / "meta.json").write_text(json.dumps(meta))
    loaded, data = load_groups(groups, "val")
    assert loaded["missing_features"] == ["routes_hit", "clip_text_max"]
    assert data["features"].shape[-1] == len(settings.FEATURES)
    assert (data["features"][..., settings.FEATURE_INDEX["routes_hit"]] == 0).all()


def test_ws4_signals_adapter_with_a_fake_user_model():
    from mmrr.v3.ranker.user_signals import WS4UserModel

    store = FakeStore()
    side = F.ItemSide.from_store(store, None)
    rng = np.random.default_rng(9)
    items = rng.normal(size=(N_ITEMS, 8)).astype(np.float32)

    class State:
        def __init__(self, histories):
            self.histories = histories
            self.short = rng.normal(size=(len(histories), 8)).astype(np.float32)
            self.interests = rng.normal(size=(len(histories), 4, 8)).astype(np.float32)

    class Fake:
        item_ids = store.item_ids
        seen = []

        def encode(self, histories):
            self.seen.append(histories)
            return State(histories)

        def score_all(self, state, exclude_history=True):
            return state.short @ items.T

        def item_embeddings(self):
            return items

    um = WS4UserModel(Fake(), store.item_ids)
    history_rows = side.rows(np.array([[-1, 10, 11], [-1, -1, 12]]))
    cand_rows = side.rows(np.array([[20, 21], [22, 23]]))
    scores, interest = um.signals(history_rows, cand_rows)
    assert Fake.seen[0] == [[10, 11], [12]]
    assert scores.shape == (2, N_ITEMS) and interest.shape == (2, 2)
    rows = [pool_row(rng, "u", [10, 11]), pool_row(rng, "w", [12])]
    arrays = build_arrays(rows, [np.arange(40)] * 2, [0, 1], side, None, um, [[10, 11], [12]], [2, 1], -1,
                          [True, True], 50, 40)
    assert np.isfinite(arrays["features"]).all()
    assert arrays["features"][..., settings.FEATURE_INDEX["um_interest_max"]].std() > 0


def test_coarse_order_and_pick():
    from mmrr.v3.ranker.groups import coarse_order, coarse_pick

    cfg = {"coarse": "seq"}
    seq = np.array([3, 0, 1, 2, 0])
    assert coarse_order(cfg, 5, seq, None).tolist() == [2, 3, 0, 1, 4]
    assert coarse_order({"coarse": "prerank"}, 3, seq, np.array([0.1, 0.9, 0.5])).tolist() == [1, 2, 0]
    assert coarse_order({"coarse": "pool"}, 3, seq, None).tolist() == [0, 1, 2]
    order = np.arange(300)[::-1]
    pick, t = coarse_pick(300, 5, order, 200, 150, query_rng(1, "q"))
    assert len(pick) == 200 and pick[t] == 5 and set(range(150, 300)) <= set(pick.tolist())
    assert np.all(np.diff(pick) > 0)


def test_exclude_folds_and_pool_size_default():
    from mmrr.v3.ranker.train import legacy_config, select_training

    cfg = settings.load(overrides={"training": {"exclude_folds": [1]}})
    data = {"query_id": np.arange(6), "fold": np.array([0, 1, 1, 2, 0, 1]), "is_last": np.ones(6, bool),
            "user": np.arange(6)}
    assert select_training(data, cfg).tolist() == [0, 3, 4]
    assert settings.load(overrides={"pool": "ws5"})["pool_k"] == 650
    assert settings.load(overrides={"pool": "ws5", "pool_k": 600})["pool_k"] == 600
    plain = settings.load()
    assert "exclude_folds" not in legacy_config(plain)["training"] and legacy_config(cfg) is cfg


def test_prerank_alignment_and_coarse_keep(monkeypatch):
    from mmrr.v3.ranker import groups as G
    from mmrr.v3.ranker.scoring import coarse_keep

    assert G.prerank_aligned([5, 6, 7], None) is None
    aligned = G.prerank_aligned([5, 6, 7], {7: 2.0, 5: 1.0})
    assert aligned[0] == 1.0 and np.isneginf(aligned[1]) and aligned[2] == 2.0
    monkeypatch.setattr(G, "ws5_coarse_scores", lambda cfg, fold: {"by_query": {"q": {7: 2.0, 5: 1.0, 6: 0.5}}}
                        if cfg["coarse"] == "prerank" else None)
    rows = [{"query_id": "q", "candidates": [5, 6, 7, 8], "route_ranks": {"seq": [2, None, 1, 3]}}]
    assert coarse_keep({"coarse": "prerank"}, rows, 5, 2).tolist() == [[True, False, True, False, False]]
    # candidates the prerank did not pass on are never kept, even when keep is larger
    assert coarse_keep({"coarse": "prerank"}, rows, 5, 4)[0, 3] == False  # noqa: E712
    assert coarse_keep({"coarse": "seq"}, rows, 5, 2).tolist() == [[True, False, True, False, False]]
    _, position = coarse_keep({"coarse": "prerank"}, rows, 5, 4, with_rank=True)
    assert position.tolist() == [[2, 3, 1, 0, 0]]    # coarse positions; the unscored candidate is not passed on
    with pytest.raises(ValueError):    # an artifact name passed as the coarse order must not fall back to pool order
        G.coarse_order({"coarse": "prerank_v2_s2025"}, 4, np.array([2, 0, 1, 3]), None)


def test_coarse_view_names(tmp_path, monkeypatch):
    from mmrr.v3 import contracts
    from mmrr.v3.ranker import scoring as S

    monkeypatch.setattr(S.paths, "artifact_dir", lambda ws, name: tmp_path / name)
    (tmp_path / "prerank_v2_s1").mkdir()
    (tmp_path / "prerank_v2_s1" / "MANIFEST.json").write_text("{}")
    cfg = {"coarse": "seq", "prerank_artifact": "prerank_ce_v2_s1"}
    assert S.coarse_view(cfg, "prerank") == {**cfg, "coarse": "prerank"}
    assert S.coarse_view(cfg, "seq")["coarse"] == "seq"
    assert S.coarse_view(cfg, "prerank_v2_s1") == {"coarse": "prerank", "prerank_artifact": "prerank_v2_s1"}
    with pytest.raises(contracts.ContractError):
        S.coarse_view(cfg, "prerank_missing")


def test_teacher_scores_follow_pool_columns(tmp_path, monkeypatch):
    from mmrr.v3.ranker import groups as G
    from mmrr.v3.ranker import scoring as S

    store = FakeStore()
    groups = tmp_path / "groups"
    groups.mkdir()
    write_groups(groups, store, np.random.default_rng(8))
    cfg = settings.load(overrides={"training": {"epochs": 1, "batch_groups": 16, "threads": 1}})
    fit(cfg, groups, tmp_path / "run", store=store, log=lambda *_: None)
    _, data = load_groups(groups, "train")
    blob = torch.load(tmp_path / "run" / "best.pt", weights_only=False)
    blob["config"] = {**blob["config"], "pool": "ws5"}
    torch.save(blob, tmp_path / "run" / "ws5.pt")
    width = data["candidates"].shape[1]
    code = settings.layout("ws5")

    def fake_fold(cfg_, fold, directory, limit=None, *, sink=None, all_candidates=False):
        assert all_candidates and directory is None and fold == 1
        feats = settings.select(data["features"][:7], settings.V2, code)
        cand = data["candidates"][:7].copy()
        cand[0, -3:] = -1
        sink({"query_id": data["query_id"][:7], "history": data["history"][:7], "candidates": cand,
              "features": feats})
        return {"groups": 7, "seconds": 0.0}

    monkeypatch.setattr(G, "ws5_train_fold", fake_fold)
    path = S.teacher_scores_train(tmp_path / "run" / "ws5.pt", 1, tmp_path / "teacher", threads=1, store=store,
                                  log=lambda *_: None)
    with np.load(path) as out:
        assert out["scores"].shape == (7, width) and list(out["query_id"]) == [str(q) for q in data["query_id"][:7]]
        assert np.isneginf(out["scores"][0, -3:]).all() and np.isfinite(out["scores"][1]).all()


def test_user_model_id_width_survives_checkpoint(tmp_path, monkeypatch):
    from mmrr.v3.ranker import user_signals

    store = FakeStore()
    groups = tmp_path / "groups"
    groups.mkdir()
    write_groups(groups, store, np.random.default_rng(9))
    folds = []

    def fake_init(item_ids, artifact, fold=None):
        folds.append(fold)
        return torch.randn(len(item_ids) + F.ROW_OFFSET, 24) * 0.1

    monkeypatch.setattr(user_signals, "id_initialisation", fake_init)
    cfg = settings.load(overrides={"model": {"item_id": "user_model"},
                                   "training": {"epochs": 1, "batch_groups": 16, "threads": 1}})
    fit(cfg, groups, tmp_path / "run", store=store, log=lambda *_: None)
    xfit = settings.load(overrides={"model": {"item_id": "user_model"},
                                    "training": {"epochs": 1, "batch_groups": 16, "threads": 1, "exclude_folds": [1]}})
    fit(xfit, groups, tmp_path / "xfit", store=store, log=lambda *_: None)
    assert folds == [None, 1]   # a cross-fitted run starts from the fold model, which never saw fold 1
    model, _ = load_checkpoint(tmp_path / "run" / "best.pt")
    assert model.id_emb.weight.shape[1] == 24


def test_ws4_signals_reuse_the_serving_state():
    from mmrr.v3.ranker.user_signals import WS4UserModel

    store = FakeStore()
    side = F.ItemSide.from_store(store, None)
    items = np.random.default_rng(3).normal(size=(N_ITEMS, 8)).astype(np.float32)

    class State:
        def __init__(self, histories):
            self.histories = histories
            self.short = np.stack([items[[h - 10 for h in hist]].mean(0) for hist in histories])
            self.interests = np.stack([items[[h - 10 for h in hist]][:1].repeat(2, 0) for hist in histories])

    class Fake:
        item_ids = store.item_ids
        calls = 0

        def encode(self, histories):
            Fake.calls += 1
            return State(histories)

        def score_all(self, state, exclude_history=True):
            return state.short @ items.T

        def item_embeddings(self):
            return items

    um = WS4UserModel(Fake(), store.item_ids)
    history_rows = side.rows(np.array([[-1, 10, 11], [-1, -1, 12]]))
    cand_rows = side.rows(np.array([[20, 21], [22, 23]]))
    fresh = um.signals(history_rows, cand_rows)
    assert Fake.calls == 1
    reused = um.signals(history_rows, cand_rows, state=State([[10, 11], [12]]))
    assert Fake.calls == 1
    assert np.allclose(fresh[0], reused[0]) and np.allclose(fresh[1], reused[1])
    assert np.allclose(fresh[0], Fake().score_all(State([[10, 11], [12]])), atol=1e-5)


def test_sampling_correction_follows_the_coarse_head():
    from mmrr.v3.ranker.train import Tensors

    t = Tensors.__new__(Tensors)
    t.candidates = torch.tensor([[5, 6, 7, 8, 9, 0]])
    t.target = torch.tensor([1])
    # coarse ranks (lower = better); the head of 2 non-target candidates is positions 3 and 0
    t.set_sampling(2, 10, coarse_rank=np.array([[2.0, 0.5, 9.0, 1.0, 5.0, 0.0]]))
    assert (t.log_q[0] < 0).tolist() == [False, False, True, False, True, False]
    assert torch.allclose(t.log_q[0, 2], torch.log(torch.tensor(2 / 7)))
    t.set_sampling(2, 10)   # pool order: the first two non-target candidates are the head
    assert (t.log_q[0] < 0).tolist() == [False, False, False, True, True, False]
    t.set_sampling(2, 10, sampled=np.array([[True, True, False, False, False, False]]))
    assert (t.log_q[0] < 0).tolist() == [True, False, False, False, False, False]


def test_exposure_report_buckets_and_coverage():
    from mmrr.v3.ranker.scoring import exposure_report

    class Items:
        item_ids = np.arange(100, 130)
        train_freq = np.array([0, 5, 50, 500] * 7 + [0, 0])

        def __len__(self):
            return len(self.item_ids)

        def rows(self, items):
            return np.searchsorted(self.item_ids, np.asarray(items))

        def vec(self, rows):
            return np.eye(len(self.item_ids), 4)[np.minimum(rows, len(self.item_ids) - 1)]

        def l1(self, rows):
            return np.asarray(rows) % 3

        def freq(self, rows):
            return self.train_freq[np.minimum(rows, len(self.item_ids) - 1)]

    cands = np.tile(np.arange(100, 120), (4, 1))
    logits = -np.tile(np.arange(20, dtype=float), (4, 1))
    logits[1, 0] = -np.inf
    data = {"candidates": cands}
    out = exposure_report(data, logits, [1, 2, None, 12], [100, 101, 102, 103], items=Items())
    assert out["coverage@10"] == 11 / 30          # rows 0, 2, 3 show 100..109; row 1 shows 101..110
    b = out["HR@10_by_target_train_freq"]
    assert b["0"] == {"n": 1, "HR@10": 1.0} and b["1-10"]["HR@10"] == 1.0
    assert b["11-100"]["HR@10"] == 0.0 and b[">100"]["HR@10"] == 0.0
    assert out["lowfreq_HR@10"] == 1.0


def test_decomposition_counts_new_kept_dropped_on_a_ws5_pool():
    from mmrr.v3.ranker.scoring import decomposition

    routes = ("seq", "cf")
    rows = [{"user": "a", "target_rank": 3, "route_ranks": {"seq": [1, 2, 5], "cf": [None, None, None]}},
            {"user": "b", "target_rank": 600, "route_ranks": {"seq": [None] * 600, "cf": [None] * 599 + [4]}},
            {"user": "c", "target_rank": 20, "route_ranks": {"seq": [1] * 20, "cf": [2] * 20}},
            {"user": "d", "target_rank": None, "route_ranks": {}}]
    ours = {"a": 2, "b": 7, "c": 40, "d": None}
    v2 = {"a": 1, "b": None, "c": 5, "d": 3}
    out = decomposition(rows, ours, v2, routes)
    assert out["totals"] == {"targets": 3, "kept": 1, "new": 1, "dropped": 1}
    assert out["by_pool_rank"][">400"] == {"targets": 1, "new": 1}
    assert out["by_route"]["cf"] == {"targets": 2, "new": 1, "dropped": 1}
    assert out["by_routes"]["seq+cf"] == {"targets": 1, "dropped": 1}


def test_pool_score_is_recomputed_with_the_training_pool_weights():
    from types import SimpleNamespace

    from mmrr.v3.ranker.scoring import RankerScorer

    ranks = {"seq": [1, None, 3], "cf": [2, 1, None]}
    equal = F.rrf_scores(ranks, 3)
    assert np.allclose(equal, [1 / 61 + 1 / 62, 1 / 61, 1 / 63])
    weighted = F.rrf_scores(ranks, 3, {"constant": 60, "weights": {"seq": 8}})
    assert np.allclose(weighted, [8 / 61 + 1 / 62, 1 / 61, 8 / 63])
    scorer = RankerScorer.__new__(RankerScorer)
    scorer.pool_rrf = F.DEFAULT_POOL_RRF
    pool = SimpleNamespace(items=[5, 6, 7], scores=[9.0, 9.0, 9.0], route_ranks=ranks, route_scores={})
    row = scorer._row([1, 2], pool)   # a serving merge with other weights does not leak into pool_score
    assert np.allclose(row["scores"], equal)
    scorer.pool_rrf = None            # V2-layout models keep the pool's own scores
    assert scorer._row([1, 2], pool)["scores"] == [9.0, 9.0, 9.0]
