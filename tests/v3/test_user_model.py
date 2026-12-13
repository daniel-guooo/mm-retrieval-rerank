"""WS4 user model on a synthetic catalog (< 200 items): data, losses, training, export, API, leakage."""
import json

import numpy as np
import pytest
import torch

from mmrr.v3 import contracts
from mmrr.v3.config import config_hash
from mmrr.v3.data import queries
from mmrr.v3.user_model import data as D
from mmrr.v3.user_model import export, settings
from mmrr.v3.user_model.api import UserModel, top_items
from mmrr.v3.user_model.model import blocked_pairs, softmax_ce
from mmrr.v3.user_model.train import Trainer, id_vocabulary, write_run_config

N_ITEMS = 60
ITEM_IDS = np.arange(N_ITEMS, dtype=np.int64) * 3 + 10      # sparse raw ids 10, 13, ...


def _sequences(rng, n_users, lo, hi):
    out = []
    for _ in range(n_users):
        start = int(rng.integers(0, N_ITEMS))
        step = int(rng.integers(1, 4))
        length = int(rng.integers(lo, hi + 1))
        idx = [(start + step * k) % N_ITEMS for k in range(length)]
        if len(set(idx)) < len(idx):                       # keep sequences repeat-free like MicroLens
            idx = list(dict.fromkeys(idx)) + [i for i in range(N_ITEMS) if i not in idx][:length - len(set(idx))]
        out.append([int(ITEM_IDS[i]) for i in idx])
    return out


@pytest.fixture(scope="module")
def world(tmp_path_factory):
    root = tmp_path_factory.mktemp("um")
    rng = np.random.default_rng(0)
    data = root / "data" / "microlens"
    data.mkdir(parents=True)
    train = _sequences(rng, 80, 4, 12)
    train.append([int(i) for i in ITEM_IDS[:58]])          # one user longer than history_len + 1
    splits = {"train": train, "val": _sequences(rng, 24, 5, 9), "test": _sequences(rng, 6, 5, 9)}
    for name, seqs in splits.items():
        prefix = {"train": "u", "val": "v", "test": "t"}[name]
        (data / f"{name}.tsv").write_text("".join(f"{prefix}{i}\t{' '.join(map(str, s))}\n"
                                                  for i, s in enumerate(seqs)), encoding="utf-8")
    qdir = root / "queries"
    queries.export(root / "data", qdir, {"dataset": "microlens", "history_len": 50, "short_history_len": 5,
                                         "folds": 5, "seed": 2025})
    clip = root / "clip"
    clip.mkdir()
    np.save(clip / "item_ids.npy", ITEM_IDS)
    np.save(clip / "item_text.npy", rng.normal(size=(N_ITEMS, 8)).astype(np.float32))
    np.save(clip / "item_img.npy", rng.normal(size=(N_ITEMS, 8)).astype(np.float32))
    has = np.ones(N_ITEMS, dtype=bool)
    has[:3] = False
    np.save(clip / "item_has_img.npy", has)
    return {"root": root, "queries": qdir, "clip": clip, "train": train}


def tiny(**overrides):
    cfg = settings.load(overrides={"item_encoding": ["id", "content"], "content_vectors": "clip", "semantic_ids": "",
                                   "width": 16, "layers": 1, "heads": 2, "ffn_mult": 2, "batch_targets": 64,
                                   "max_epochs": 3, "patience": 5, "interest_heads": 2, "interest_epochs": 2,
                                   "interest_quota": 5, "id_min_freq": 2, **overrides})
    return cfg


def trainer(world, out, cfg=None, fold=None, seed=7):
    return Trainer(cfg or tiny(), seed, fold, out, threads=1, queries_dir=world["queries"], clip_dir=world["clip"],
                   log=lambda m: None)


# ---------------------------------------------------------------- data

def test_catalog_rows_reserve_pad_and_unknown():
    cat = D.Catalog(ITEM_IDS)
    assert cat.rows([10, 13, 11, 9999]).tolist() == [2, 3, D.UNKNOWN, D.UNKNOWN]
    assert cat.n_rows == N_ITEMS + 2


def test_sequences_rebuild_full_history_and_fold_exclusion(world):
    frame = contracts.read_queries(world["queries"] / "train.parquet", "train")
    cat = D.Catalog(ITEM_IDS)
    full = D.sequences_from_queries(frame, cat)
    assert full.n_targets == len(frame) == sum(len(s) - 1 for s in world["train"])
    long_user = full.users.index("u80")
    assert cat.item_ids[full.sequences[long_user] - 2].tolist() == world["train"][80]
    held = D.sequences_from_queries(frame, cat, exclude_fold=1)
    fold1 = set(frame.loc[frame["fold"] == 1, "user"])
    assert fold1 and not fold1 & set(held.users)
    # leakage: item frequencies of a fold model only count the remaining users
    expected = np.zeros(cat.n_rows, dtype=np.int64)
    for user, items in zip(full.users, full.sequences):
        if user not in fold1:
            np.add.at(expected, items, 1)
    assert np.array_equal(held.frequencies(cat.n_rows), expected)


@pytest.mark.parametrize("bucket", [True, False])
def test_window_batches_cover_each_target_once_and_are_deterministic(world, bucket):
    frame = contracts.read_queries(world["queries"] / "train.parquet", "train")
    td = D.sequences_from_queries(frame, D.Catalog(ITEM_IDS))
    seen = []
    for batch in D.window_batches(td, 50, 64, np.random.default_rng(3), bucket=bucket):
        assert batch.tokens.shape == batch.targets.shape
        for row, user in enumerate(batch.users):
            seq = td.sequences[user]
            n = int((batch.targets[row] > 0).sum())
            assert (batch.tokens[row, :n] > 0).all()
            if len(seq) <= 51:
                assert batch.targets[row, :n].tolist() == seq[1:].tolist()
                assert batch.tokens[row, :n].tolist() == seq[:-1].tolist()
            else:
                assert n == 50
            seen.append(user)
    assert sorted(seen) == list(range(len(td.sequences)))
    a = [b.tokens.tobytes() for b in D.window_batches(td, 50, 64, np.random.default_rng(3), bucket=bucket)]
    b = [b.tokens.tobytes() for b in D.window_batches(td, 50, 64, np.random.default_rng(3), bucket=bucket)]
    assert a == b


def test_prefix_batches_cap_history(world):
    frame = contracts.read_queries(world["queries"] / "train.parquet", "train")
    td = D.sequences_from_queries(frame, D.Catalog(ITEM_IDS))
    total = 0
    for batch in D.prefix_batches(td, 5, 50, np.random.default_rng(0)):
        assert batch.tokens.shape[1] <= 5
        assert ((batch.targets > 0).sum(1) == 1).all()
        total += len(batch.users)
    assert total == td.n_targets


def test_id_vocabulary_threshold():
    freq = np.array([0, 0, 5, 1, 2, 0])
    assert id_vocabulary(freq, 2).tolist() == [0, 1, 2, 1, 4, 1]


# ---------------------------------------------------------------- losses

def test_blocked_pairs_and_masked_softmax_match_manual():
    torch.manual_seed(0)
    table = torch.randn(8, 4)
    queries_ = torch.randn(3, 4)
    seqs = [torch.tensor([2, 3, 4]), torch.tensor([5, 6])]
    owner = torch.tensor([0, 0, 1])
    targets = torch.tensor([3, 4, 6])
    pos, idx = blocked_pairs(seqs, owner, targets)
    assert sorted(zip(pos.tolist(), (idx + 2).tolist())) == [(0, 2), (0, 4), (1, 2), (1, 3), (2, 5)]
    loss = softmax_ce(queries_, table, targets, (pos, idx))
    logits = queries_ @ table[2:].T
    manual = []
    for m, (t, blocked) in enumerate([(3, {2, 4}), (4, {2, 3}), (6, {5})]):
        keep = [r for r in range(2, 8) if r not in blocked]
        row = logits[m, [r - 2 for r in keep]]
        manual.append(-(row[keep.index(t)] - torch.logsumexp(row, 0)))
    assert loss.item() == pytest.approx(torch.stack(manual).mean().item(), rel=1e-5)
    smoothed = softmax_ce(queries_, table, targets, (pos, idx), label_smoothing=0.1)
    assert torch.isfinite(smoothed) and smoothed.item() > 0


def test_top_items_breaks_ties_by_item_id():
    scores = np.array([1.0, 3.0, 3.0, -np.inf, 3.0, 0.5])
    ids = np.array([5, 6, 7, 8, 9, 10])
    assert [i for i, _ in top_items(scores, ids, 2)] == [6, 7]
    assert [i for i, _ in top_items(scores, ids, 6)] == [6, 7, 9, 5, 10]


def test_config_validation():
    with pytest.raises(ValueError):
        settings.load(overrides={"item_encoding": ["id", "bogus"]})
    with pytest.raises(ValueError):
        settings.load(overrides={"item_encoding": ["id", "semantic_id"], "semantic_ids": ""})
    with pytest.raises(KeyError):
        settings.load(overrides={"typo_key": 1})
    assert settings.train_mode(settings.load()) == "window"
    assert settings.train_mode(settings.load(overrides={"history_len": 5})) == "prefix"
    off = settings.load(overrides={"ema_decay": 0.0})       # optional keys at their default leave the hash alone
    assert "ema_decay" not in off and settings.get(off, "ema_decay") == 0.0
    assert settings.load(overrides={"ema_decay": 0.99})["ema_decay"] == 0.99
    assert "window_bucket" not in settings.load(overrides={"window_bucket": True})
    assert settings.load(overrides={"window_bucket": False})["window_bucket"] is False
    with pytest.raises(ValueError):
        settings.load(overrides={"ema_decay": 1.5})
    assert settings.parse_overrides(['loss="bce_sampled"', "width=64", "item_encoding=[\"id\"]"]) == \
        {"loss": "bce_sampled", "width": 64, "item_encoding": ["id"]}


# ---------------------------------------------------------------- training, export, API

@pytest.fixture(scope="module")
def trained(world, tmp_path_factory):
    out = tmp_path_factory.mktemp("run") / "ws4-test"
    cfg = tiny()
    write_run_config(out, cfg, 7)
    assert trainer(world, out / "full", cfg).run() == "done"
    for fold in range(5):
        assert trainer(world, out / f"fold{fold}", cfg, fold=fold).run() == "done"
    return out


def test_training_exports_contract_files(trained):
    full = trained / "full"
    for name in ("model.pt", "config.json", "item_ids.npy", "item_embeddings.npy", "meta.json",
                 "ranks_val.jsonl", "metrics_val.json"):
        assert (full / name).exists(), name
    assert not (full / "checkpoint.pt").exists()
    meta = json.loads((full / "meta.json").read_text())
    assert meta["fold"] is None and meta["n_items"] == N_ITEMS and meta["split"] == "train"
    assert meta["config_sha256"] == config_hash(tiny())
    assert meta["interest"]["epoch"] == 2
    emb = np.load(full / "item_embeddings.npy")
    assert emb.shape == (N_ITEMS, 16) and emb.dtype == np.float32 and np.isfinite(emb).all()
    metrics = json.loads((full / "metrics_val.json").read_text())
    assert 0 <= metrics["HR@10"] <= 1 and "interest_routes" in metrics and metrics["p95_ms"] > 0


def test_fold_models_never_see_their_fold(world, trained):
    frame = contracts.read_queries(world["queries"] / "train.parquet", "train")
    for fold in range(5):
        meta = json.loads((trained / f"fold{fold}" / "meta.json").read_text())
        assert meta["fold"] == fold
        assert meta["n_train_users"] == frame.loc[frame["fold"] != fold, "user"].nunique()
        assert meta["n_train_targets"] == int((frame["fold"] != fold).sum())


def test_user_model_api_matches_training_ranks(world, trained):
    model = UserModel.load(trained)
    assert model.fold is None and np.array_equal(model.item_ids, ITEM_IDS)
    val = contracts.read_queries(world["queries"] / "val.parquet", "val")
    histories = [list(h) for h in val["history"]]
    state = model.encode(histories)
    assert state.short.shape == (len(val), 16) and state.interests.shape == (len(val), 2, 16)
    scores = model.score_all(state)
    assert scores.shape == (len(val), N_ITEMS)
    rows = model.catalog.rows(histories[0]) - 2
    assert np.isneginf(scores[0, rows]).all()
    assert np.isfinite(model.score_all(state, exclude_history=False)).all()
    ranks = model.rank_of(state, val["target"].tolist())
    written = {r["query_id"]: r["rank"] for r in contracts.read_rows(trained / "full" / "ranks_val.jsonl")}
    assert [written[q] for q in val["query_id"]] == ranks.tolist()
    top = model.topk(state, 10)
    assert all(len(t) == 10 and not set(i for i, _ in t) & set(h) for t, h in zip(top, histories))
    assert np.array_equal(model.item_embeddings(), np.load(trained / "full" / "item_embeddings.npy"))
    assert model.score_interests(state).shape == (len(val), 2, N_ITEMS)
    empty = model.encode([[]])
    assert np.isfinite(empty.short).all()
    fold2 = UserModel.load(trained, fold=2)
    assert fold2.fold == 2
    with pytest.raises(ValueError):
        UserModel.load(trained / "full", fold=3)        # consumers must get the fold they ask for
    with pytest.raises(FileNotFoundError):
        UserModel.load(trained / "nowhere")


@pytest.mark.parametrize("extra", [{}, {"ema_decay": 0.8, "lr_decay_epochs": 2}])
def test_resume_reproduces_uninterrupted_run(world, tmp_path, extra):
    cfg = tiny(interest_epochs=1, **extra)
    a, b = tmp_path / "a", tmp_path / "b"
    assert trainer(world, a, cfg).run() == "done"
    t = trainer(world, b, cfg)
    assert t.run(max_minutes=0) == "paused"          # one epoch, then out of time
    assert (b / "checkpoint.pt").exists() and not (b / "meta.json").exists()
    assert trainer(world, b, cfg).run(max_minutes=0) == "paused"
    assert trainer(world, b, cfg).run() == "done"
    assert np.array_equal(np.load(a / "item_embeddings.npy"), np.load(b / "item_embeddings.npy"))
    assert (a / "ranks_val.jsonl").read_bytes() == (b / "ranks_val.jsonl").read_bytes()
    assert trainer(world, b, cfg).run() == "exists"
    with pytest.raises(ValueError):
        write_run_config(tmp_path / "r", cfg, 1)
        write_run_config(tmp_path / "r", tiny(width=32, heads=2), 1)


def test_ablation_variants_train(world, tmp_path):
    rng = np.random.default_rng(1)
    vec_dir, sid_dir = tmp_path / "vec", tmp_path / "sid"
    vectors = rng.normal(size=(N_ITEMS, 6)).astype(np.float32)
    vectors /= np.linalg.norm(vectors, axis=1, keepdims=True)
    contracts.write_vectors(vec_dir, ITEM_IDS[::-1], vectors[::-1], {"name": "aligned_test", "source": "test"})
    contracts.write_semantic_ids(sid_dir, ITEM_IDS, rng.integers(0, 8, size=(N_ITEMS, 3)),
                                 {"codebook_size": 8})
    variants = [
        {"item_encoding": ["id", "semantic_id", "content"], "content_vectors": f"dir:{vec_dir}",
         "semantic_ids": f"dir:{sid_dir}"},
        {"item_encoding": ["id"], "interest_heads": 0},
        {"item_encoding": ["content"]},
        {"loss": "bce_sampled", "bce_negatives": 2},
        {"history_len": 5, "label_smoothing": 0.1},
        {"interest_detach": False, "interest_weight": 0.5, "bf16": True},
        {"score": "cosine", "temperature": 0.1},
        {"ema_decay": 0.9, "lr_decay_epochs": 2},
        {"window_bucket": False},
    ]
    for i, overrides in enumerate(variants):
        cfg = tiny(max_epochs=1, interest_epochs=1, **overrides)
        assert trainer(world, tmp_path / f"v{i}", cfg).run() == "done", overrides
        model = UserModel.load(tmp_path / f"v{i}")
        assert np.isfinite(model.item_embeddings()).all()
        if overrides.get("score") == "cosine":
            assert np.allclose(np.linalg.norm(model.item_embeddings(), axis=1), 1, atol=1e-5)
            state = model.encode([[10, 13, 16]])
            assert np.allclose(np.linalg.norm(state.short, axis=1), 1, atol=1e-5)
            val = contracts.read_queries(world["queries"] / "val.parquet", "val")
            st = model.encode([list(h) for h in val["history"]])
            written = {r["query_id"]: r["rank"] for r in contracts.read_rows(tmp_path / f"v{i}" / "ranks_val.jsonl")}
            assert [written[q] for q in val["query_id"]] == model.rank_of(st, val["target"].tolist()).tolist()
    inputs = D.load_item_inputs(tiny(**variants[0]), D.Catalog(ITEM_IDS), None)
    assert np.allclose(inputs.content[2:], vectors)        # realigned from reversed order
    assert inputs.codes[2:].min() >= 1 and inputs.codes[:2].sum() == 0


def test_export_record_and_publish(world, trained, tmp_path, monkeypatch):
    summary = export.assemble(trained, [None, *range(5)])
    assert set(summary["folds"]) == {"full", "fold0", "fold1", "fold2", "fold3", "fold4"}
    record = export.run_record(summary, "artifacts/ws4/x")
    path = contracts.save_run_record(record, tmp_path / "runs")
    assert json.loads(path.read_text())["metrics"]["HR@10"] == summary["val"]["HR@10"]
    monkeypatch.setenv("MMRR_SHARED_ROOT", str(tmp_path / "shared"))
    target = contracts.publish(trained, "WS4", "user_model_test")
    contracts.verify_published(target)
    loaded = UserModel.load(target, fold=4)
    assert loaded.fold == 4
    (trained / "fold1" / "checkpoint.pt").write_bytes(b"x")
    try:
        with pytest.raises(ValueError):
            export.assemble(trained, [None, 1])
    finally:
        (trained / "fold1" / "checkpoint.pt").unlink()


def test_cli_lists_user_model_commands():
    from mmrr.v3 import cli
    assert {"v3-fit-user-model", "v3-export-user-model"} <= set(cli.discover())


def test_fit_command_runs_folds_in_order_with_epoch_cap(world, tmp_path, monkeypatch):
    from mmrr.v3 import cli
    from mmrr.v3.commands import fit_user_model
    out = tmp_path / "run"
    base = ["v3-fit-user-model", "--run-id", "x", "--seed", "3", "--fold", "all", "--threads", "1",
            "--output-root", str(out), "--queries-dir", str(world["queries"]), "--clip-dir", str(world["clip"]),
            "--set", "width=16", "--set", "layers=1", "--set", "heads=2", "--set", "ffn_mult=2",
            "--set", "batch_targets=64", "--set", "max_epochs=3", "--set", "interest_heads=2",
            "--set", "interest_epochs=1", "--set", "interest_quota=5", "--set", 'item_encoding=["id","content"]',
            "--set", 'content_vectors="clip"', "--set", 'semantic_ids=""']
    calls = []

    class Paused:
        def __init__(self, cfg, seed, fold, out, **kw):
            calls.append((fold, kw["max_epochs"]))
            (out).mkdir(parents=True, exist_ok=True)

        def run(self, minutes):
            return "paused"

    monkeypatch.setattr(fit_user_model, "Trainer", Paused)
    assert cli.main(base) == 75 and calls == [(None, None)]       # a paused full model blocks every fold
    calls.clear()
    assert cli.main(base[:6] + ["folds"] + base[7:]) == 75 and calls == []   # folds wait for the full model
    monkeypatch.undo()
    assert cli.main(base + ["--max-minutes", "5"]) == 0
    full = json.loads((out / "full" / "meta.json").read_text())
    for fold in range(5):
        meta = json.loads((out / f"fold{fold}" / "meta.json").read_text())
        assert meta["max_epochs"] == full["best_epoch"] and meta["epochs_run"] <= full["best_epoch"]
    summary = export.assemble(out, [None, *range(5)])
    assert summary["run_id"] == "run" and len(summary["folds"]) == 6
