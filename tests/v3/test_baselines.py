import json

import numpy as np
import pytest
import torch

from mmrr.v3 import contracts, paths
from mmrr.v3.baselines import classical, data, evaluate, neural, runner
from mmrr.v3.baselines.api import BaselineUserModel
from mmrr.v3.baselines.models import ENCODERS
from mmrr.v3.data import queries

CFG = {"dataset": "microlens", "history_len": 50, "short_history_len": 5, "folds": 5, "seed": 2025}


@pytest.fixture
def toy_env(toy_data, tmp_path, monkeypatch):
    """Toy query tables, a 60-item catalog and a tiny config, with outputs under tmp_path."""
    qdir = tmp_path / "queries"
    queries.export(toy_data, qdir, CFG)
    out = tmp_path / "out"
    (out / "cat").mkdir(parents=True)
    np.save(out / "cat" / "item_ids.npy", np.arange(1, 61, dtype=np.int64))
    monkeypatch.setattr(paths, "OUTPUT_ROOT", out)
    monkeypatch.setattr(paths, "V3_OUTPUT", out / "v3")
    cfg = json.loads(runner.CONFIG.read_text(encoding="utf-8"))
    cfg["catalog"] = "cat/item_ids.npy"
    for name in runner.NEURAL:
        cfg["models"][name].update(dim=8, heads=2, max_epochs=2, patience=1, batch_size=4)
    path = tmp_path / "baselines.json"
    path.write_text(json.dumps(cfg), encoding="utf-8")
    return qdir, path, tmp_path


def test_repo_config_is_valid_and_within_tuning_budget():
    cfg = runner.load_file()
    for name in runner.MODELS:
        assert len(cfg["grids"].get(name, {"points": []})["points"]) <= runner.MAX_GRID
        runner.resolve(name)


def test_catalog_rows_are_one_based_and_unknown_is_zero():
    catalog = data.Catalog(np.array([3, 7, 9], dtype=np.int64))
    assert catalog.rows([7, 3, 9, 4, 100]).tolist() == [2, 1, 3, 0, 0]


def test_train_sequences_rebuild_the_tsv(toy_env):
    qdir, _, _ = toy_env
    catalog = data.Catalog(np.arange(1, 61, dtype=np.int64))
    seqs = sorted(s.tolist() for s in data.train_sequences(catalog, qdir))
    assert seqs == sorted([[1, 2, 3, 4], [5, 6, 7], [1, 3, 5, 7, 9], [2, 4, 6], [8, 9, 10]])


def test_windows_supervise_each_target_once_with_capped_context():
    seq = np.arange(1, 13)  # 11 targets
    for cap in (3, 5, 50):
        w = data.windows([seq], cap)
        targets = []
        for tokens, first in zip(w.tokens, w.supervise_from):
            assert len(tokens) <= cap + 1
            for pos in range(first, len(tokens)):
                context = tokens[:pos]
                expected = seq[max(0, tokens[pos] - 1 - cap):tokens[pos] - 1]
                assert context.tolist() == expected.tolist()
                targets.append(int(tokens[pos]))
        assert targets == list(range(2, 13))


def test_rank_rule_excludes_history_and_splits_ties():
    scores = torch.tensor([[0.0, 5.0, 4.0, 4.0, 4.0, 1.0]])
    # target row 3 ties with rows 2 and 4; row 1 is higher but in the history.
    assert evaluate.ranks_from_scores(scores, [np.array([1])], np.array([3])).tolist() == [2]
    assert evaluate.ranks_from_scores(scores, [np.array([1])], np.array([3]), False).tolist() == [3]
    assert evaluate.ranks_from_scores(scores, [np.array([1])], np.array([0])).tolist() == [0]


def test_classical_baselines_score_the_catalog():
    seqs = [np.array([1, 2, 3]), np.array([2, 3, 4]), np.array([1, 3])]
    pop = classical.Popularity(seqs, 5).score([np.array([1])])
    assert pop.shape == (1, 6) and pop[0, 3] == 3
    knn = classical.ItemKNN(seqs, 5, window=1, forward=1.0, neighbors=2)
    scores = knn.score([np.array([2])])
    assert scores.shape == (1, 6) and scores[0, 3] > scores[0, 1] and scores[0, 5] == 0


@pytest.mark.parametrize("name", sorted(ENCODERS))
def test_encoders_are_causal_where_required(name):
    torch.manual_seed(0)
    model = ENCODERS[name](20, dim=8, max_len=6, dropout=0.0, layers=1, heads=2, ffn=2).eval()
    a = torch.tensor([[3, 4, 5, 6, 0]])
    b = torch.tensor([[3, 4, 5, 9, 0]])
    out_a, out_b = model(a), model(b)
    assert out_a.shape == (1, 5, 8)
    if model.causal:
        assert torch.allclose(out_a[:, :3], out_b[:, :3], atol=1e-6)
        state = model.state([torch.tensor([3, 4, 5])])
        assert torch.allclose(state, out_a[:, 2], atol=1e-6)
    assert model.logits(out_a[0]).shape == (5, 21)


def test_ce_loss_masks_prefix_but_never_the_target():
    inputs = torch.tensor([[1, 2, 3]])
    rows, cols = torch.tensor([0, 0]), torch.tensor([0, 2])
    target = torch.tensor([2, 1])  # second target repeats an item of its prefix
    columns = neural.masked_columns(inputs, rows, cols, target, True, 99, True)
    assert set(columns[0].tolist()) == {0, 1}
    assert 1 not in columns[1].tolist() and {2, 3} <= set(columns[1].tolist())
    assert neural.masked_columns(inputs, rows, cols, target, True, 99, False).tolist() == [[0], [0]]


def test_cloze_batch_masks_last_item_for_extra_windows():
    w = data.Windows([np.array([1, 2, 3, 4]), np.array([2, 3, 4, 5])], np.array([1, 3]))
    inputs, labels = neural.cloze_batch(w, np.array([0, 1]), 99, 0.5, 0.0, np.random.default_rng(0))
    assert inputs[1].tolist() == [2, 3, 4, 99] and labels[1].tolist() == [0, 0, 0, 5]
    assert (labels[0] > 0).any()


@pytest.mark.parametrize("name", ["pop", "itemknn", "sasrec_ce", "sasrec_bce", "gru4rec", "bert4rec", "hstu"])
def test_run_writes_ranks_metrics_and_record(toy_env, name):
    qdir, config, tmp = toy_env
    runs = tmp / "runs"
    runs.mkdir()
    result = runner.run(name, 50, 2025, record=True, queries=qdir, config_path=config, runs_dir=runs,
                        log=lambda *_: None)
    assert result["status"] == "done"
    eval_dir = paths.V3_OUTPUT / "eval" / result["run_id"]
    rows = list(contracts.read_rows(eval_dir / "ranks.jsonl", contracts.validate_rank_row))
    assert {r["query_id"] for r in rows} == {"v1__58", "v2__2"}
    assert all(r["rank"] is None or r["rank"] <= r["rank_with_history"] for r in rows)
    record = contracts.load_run_records(runs)[0]
    assert record["run_id"] == result["run_id"] and 0 <= record["metrics"]["HR@10"] <= 1
    if name in runner.NEURAL:
        model_dir = paths.V3_OUTPUT / "user_model" / result["run_id"]
        user_model = BaselineUserModel.load(model_dir)
        state = user_model.encode([[3, 4], [10]])
        scores = user_model.score_all(state)
        assert scores.shape == (2, 60) and np.isneginf(scores[0, [2, 3]]).all()
        assert user_model.item_embeddings().shape[0] == 60
        top = user_model.topk(state, 5)
        assert len(top[0]) == 5 and all(item not in (3, 4) for item, _ in top[0])


def test_paused_run_resumes_to_the_same_result(toy_env):
    qdir, config, _ = toy_env
    first = runner.run("sasrec_ce", 5, 2026, max_minutes=0.0, queries=qdir, config_path=config, log=lambda *_: None)
    assert first["status"] == "paused"
    done = runner.run("sasrec_ce", 5, 2026, queries=qdir, config_path=config, log=lambda *_: None)
    assert done["status"] == "done" and done["history_len"] == 5


def test_test_split_is_refused(toy_env):
    qdir, _, _ = toy_env
    with pytest.raises(PermissionError):
        data.holdout(data.Catalog(np.arange(1, 61, dtype=np.int64)), 50, qdir, split="test")


def test_report_tables_and_publish(toy_env, monkeypatch):
    qdir, config, tmp = toy_env
    runs = tmp / "runs"
    runs.mkdir()
    shared = tmp / "shared"
    monkeypatch.setenv("MMRR_SHARED_ROOT", str(shared))
    from mmrr.v3.baselines import publish, report

    ids = []
    for seed in (2025, 2026):
        result = runner.run("sasrec_ce", 50, seed, record=True, queries=qdir, config_path=config, runs_dir=runs,
                            log=lambda *_: None)
        ids.append(result["run_id"])
    tuned = runner.run("gru4rec", 50, 2025, tag="t00", queries=qdir, config_path=config, log=lambda *_: None)
    rows = report.tuning_rows()
    assert [r["run_id"] for r in rows] == [tuned["run_id"]]
    table = report.results_table(report.final_records(runs))
    assert "| sasrec_ce | 50 | 2 |" in table
    result = report.paired(ids[0], ids[1])
    assert set(result) == {"HR@10", "NDCG@10", "Recall@400"} and result["HR@10"]["n"] == 2
    assert report.fmt_interval({"diff": 0.01, "ci_low": -0.002, "ci_high": 0.02}, True) == "+1.00 [-0.20, +2.00]"
    published = publish.user_model(ids[0], "sasrec_ce_toy")
    contracts.verify_published(published)
    vec_ids, vectors, meta = contracts.read_vectors(published / "vectors")
    assert len(vec_ids) == 60 and np.allclose(np.linalg.norm(vectors, axis=1), 1, atol=1e-5)
    bundle = publish.ranks(ids, "ranks_toy")
    assert (bundle / f"{ids[0]}.ranks.jsonl").exists()


def test_final_run_can_reuse_a_matching_tuning_checkpoint(toy_env):
    qdir, config, _ = toy_env
    tuned = runner.run("hstu", 5, 2025, tag="t00", queries=qdir, config_path=config, log=lambda *_: None)
    final = runner.run("hstu", 5, 2025, reuse=tuned["run_id"], queries=qdir, config_path=config, log=lambda *_: None)
    assert final["metrics"] == tuned["metrics"]
    with pytest.raises(ValueError, match="another configuration"):
        runner.run("hstu", 5, 2026, reuse=tuned["run_id"], queries=qdir, config_path=config, log=lambda *_: None)
