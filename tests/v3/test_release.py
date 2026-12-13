"""WS9: release config, per-seed chain switching, freeze records, one-time test guard, decision rule."""
from __future__ import annotations

import copy
import json

import numpy as np
import pytest

from mmrr.v3 import contracts, paths
from mmrr.v3.release import evaluate, freeze, spec


# ---------------------------------------------------------------- release.json and chains

def test_release_config_declares_mainline_v2_and_three_seeds():
    cfg = spec.load()
    assert cfg["seeds"] == [2025, 2026, 2027]
    main = spec.mainline_control(cfg)
    assert main["seed"] == cfg["mainline_seed"] and not main.get("overrides")
    kinds = {c["kind"] for c in cfg["controls"]}
    assert {"v2_reference", "serve"} <= kinds
    serve_seeds = {c["seed"] for c in cfg["controls"] if c["kind"] == "serve" and not c.get("overrides")}
    assert serve_seeds == set(cfg["seeds"])


@pytest.mark.parametrize("mutate, message", [
    (lambda c: c["controls"].append(dict(c["controls"][0])), "unique"),
    (lambda c: c["controls"].append({"name": "x", "kind": "magic"}), "kind"),
    (lambda c: c["controls"].append({"name": "x", "kind": "serve"}), "seed"),
    (lambda c: c["controls"].append({"name": "x", "kind": "baseline"}), "path"),
    (lambda c: c["controls"].append({"name": "x", "kind": "serve", "seed": 1, "extra": 1}), "unknown"),
    (lambda c: c.update(controls=[x for x in c["controls"] if x["kind"] != "v2_reference"]), "V2"),
    (lambda c: c.update(controls=[x for x in c["controls"] if x["name"] != "v3_mainline"]), "mainline"),
])
def test_bad_controls_are_refused(mutate, message):
    cfg = copy.deepcopy(spec.load())
    mutate(cfg)
    with pytest.raises(spec.ChainError, match=message):
        spec.check_controls(cfg)


def test_serve_config_switches_all_three_stages_to_one_seed():
    cfg = spec.load()
    for seed in cfg["seeds"]:
        serve = spec.serve_config(cfg, seed)
        names = {stage: spec.artifact_name(serve[stage]["path"]) for stage in ("user_model", "prerank", "ranker")}
        assert all(name.endswith(f"_s{seed}") for name in names.values()), names
        assert serve["user_model"]["fold"] is None
        assert serve["ranker"]["factory"] == spec.base_serve(cfg)["ranker"]["factory"]


def test_serve_config_overrides_apply_after_the_chain():
    cfg = spec.load()
    serve = spec.serve_config(cfg, 2025, {"ranker": None, "deadline_ms": 99.0})
    assert serve["ranker"] is None and serve["deadline_ms"] == 99.0
    assert spec.artifact_name(serve["prerank"]["path"]) == "prerank_v2_s2025"


def test_accuracy_runs_lift_the_deadline_but_keep_control_overrides():
    cfg = spec.load()
    control = {"name": "x", "kind": "serve", "seed": 2026, "overrides": {"ranker": None}}
    serve = spec.eval_serve_config(cfg, control)
    assert serve["deadline_ms"] >= 1e5 and serve["ranker"] is None
    assert spec.serve_config(cfg, 2026)["deadline_ms"] == spec.base_serve(cfg)["deadline_ms"]


def _fake_chain(root, um="user_model_ws3_v2_s2025", pre_um=None, rank_um=None):
    (root / "artifacts" / "ws5" / "pre").mkdir(parents=True)
    (root / "artifacts" / "ws6" / "rank").mkdir(parents=True)
    (root / "artifacts" / "ws5" / "pre" / "meta.json").write_text(
        json.dumps({"user_model": {"kind": "ws4", "path_name": pre_um or um}}))
    (root / "artifacts" / "ws6" / "rank" / "config.json").write_text(
        json.dumps({"user_model": "ws4", "user_model_artifact": rank_um or um}))
    return {"user_model": {"path": f"shared:artifacts/ws4/{um}", "fold": None},
            "prerank": {"factory": "x:y", "path": "shared:artifacts/ws5/pre"},
            "ranker": {"factory": "x:y", "path": "shared:artifacts/ws6/rank"}}


def test_check_chain_accepts_one_user_model(tmp_path, monkeypatch):
    monkeypatch.setenv("MMRR_SHARED_ROOT", str(tmp_path))
    found = spec.check_chain(_fake_chain(tmp_path))
    assert found == {"user_model": "user_model_ws3_v2_s2025", "prerank": "user_model_ws3_v2_s2025",
                     "ranker": "user_model_ws3_v2_s2025"}


@pytest.mark.parametrize("stage", ["prerank", "ranker"])
def test_check_chain_refuses_mixed_seeds(tmp_path, monkeypatch, stage):
    monkeypatch.setenv("MMRR_SHARED_ROOT", str(tmp_path))
    other = {"pre_um" if stage == "prerank" else "rank_um": "user_model_ws3_v2_s2026"}
    with pytest.raises(spec.ChainError, match=stage):
        spec.check_chain(_fake_chain(tmp_path, **other))


def test_missing_artifacts_lists_unpublished_stages(tmp_path, monkeypatch):
    monkeypatch.setenv("MMRR_SHARED_ROOT", str(tmp_path))
    cfg = spec.load()
    published = tmp_path / "artifacts" / "ws4" / "user_model_ws3_v2_s2025"
    published.mkdir(parents=True)
    (published / "MANIFEST.json").write_text("{}")
    missing = spec.missing_artifacts(cfg, [2025])
    assert missing[2025] == ["ws5/prerank_v2_s2025", "ws6/ranker_v2_s2025"]


# ---------------------------------------------------------------- freeze

def test_combined_hash_is_order_free_and_content_sensitive():
    a = freeze.combined({"a": "1", "b": "2"})
    assert a == freeze.combined({"b": "2", "a": "1"})
    assert a != freeze.combined({"a": "1", "b": "3"})


def test_tree_files_skips_bytecode(tmp_path):
    (tmp_path / "pkg" / "__pycache__").mkdir(parents=True)
    (tmp_path / "pkg" / "m.py").write_text("x = 1\n")
    (tmp_path / "pkg" / "__pycache__" / "m.cpython-311.pyc").write_bytes(b"\0")
    assert list(freeze.tree_files(tmp_path / "pkg", tmp_path, (".py",))) == ["pkg/m.py"]


def test_code_and_config_digests_cover_the_repository():
    code = freeze.code_entry()
    assert code["n_files"] > 50 and len(code["sha256"]) == 64
    entry = freeze.config_entry(spec.load())
    assert "configs/v3/serve.json" in entry["files"] and "configs/v3/release.json" in entry["files"]
    assert "configs/v2/e1.json" in entry["files"]
    assert set(entry["serve_controls"]) == {c["name"] for c in spec.load()["controls"] if c["kind"] == "serve"}


def test_artifact_dirs_cover_every_declared_chain():
    dirs = freeze.artifact_dirs(spec.load())
    for seed in (2025, 2026, 2027):
        for name in spec.chain_names(spec.load(), seed).values():
            assert f"artifacts/{name}" in dirs
    assert "artifacts/ws3/vectors_aligned" in dirs and "artifacts/ws2/sasrec_ce_h50_s2025" in dirs
    assert any(d.startswith("seed_outputs/v2_frozen_models") for d in dirs)


def test_record_hash_ignores_time_and_detects_edits():
    record = {"frozen": True, "created_at": "t1", "code": {"git_commit": "a", "sha256": "x"}, "configs": {"k": 1}}
    record["sha256"] = freeze.frozen_sha256(record)
    moved = {**record, "created_at": "t2", "code": {"git_commit": "b", "sha256": "x"}}
    assert freeze.frozen_sha256(moved) == record["sha256"]
    edited = {**record, "configs": {"k": 2}}
    assert freeze.frozen_sha256(edited) != record["sha256"]


def test_write_refuses_a_second_freeze(tmp_path, monkeypatch):
    monkeypatch.setattr(freeze, "output_path", lambda: tmp_path / "out" / "frozen_v3.json")
    monkeypatch.setattr(freeze, "report_path", lambda: tmp_path / "rep" / "frozen_v3.json")
    freeze.write({"frozen": True, "sha256": "x"})
    with pytest.raises(FileExistsError, match="already frozen"):
        freeze.write({"frozen": True, "sha256": "y"})


def test_query_digest_depends_on_content(tmp_path):
    import pandas as pd

    rows = [{"query_id": f"u{i}__4", "user": f"u{i}", "split": "val", "fold": -1, "prefix_end": 4,
             "history": [1, 2, 3, i + 10], "target": 7, "full_history_len": 4} for i in range(3)]
    path = tmp_path / "val.parquet"
    pd.DataFrame(rows).to_parquet(path)
    first = freeze.query_digest(path, "val")
    rows[1]["target"] = 8
    pd.DataFrame(rows).to_parquet(path)
    assert first["n"] == 3 and freeze.query_digest(path, "val")["content_sha256"] != first["content_sha256"]


def test_diff_lists_nested_changes():
    out = []
    freeze._diff("x", {"a": {"b": 1, "c": 2}}, {"a": {"b": 1, "c": 3, "d": 4}}, out)
    assert len(out) == 2 and out[0].startswith("x.a.c")


# ---------------------------------------------------------------- evaluation helpers

def test_full_catalog_ranks_break_ties_by_item_id_and_skip_watched():
    item_ids = np.array([10, 20, 30, 40])
    scores = np.array([[0.5, 0.9, 0.5, -np.inf], [0.1, 0.1, 0.1, 0.1]], dtype=np.float32)
    assert evaluate.full_catalog_ranks(scores, item_ids, [30, 20]) == [3, 2]
    assert evaluate.full_catalog_ranks(scores, item_ids, [40, 99]) == [None, None]


def test_top_lists_order_by_score_then_id():
    item_ids = np.arange(100, 150)
    scores = np.zeros((1, 50), dtype=np.float32)
    scores[0, [7, 3, 9]] = [2.0, 1.0, 1.0]
    assert evaluate.top_lists(scores, item_ids, 3) == [[107, 103, 109]]


def _seed(seed, diff, low, hr=0.13, p95=30.0):
    return {"seed": seed, "metrics": {"HR@10": hr}, "p95_ms": p95,
            "paired": {"NDCG@10": {"diff": diff, "ci_low": low}}}


def test_decision_rule_needs_two_seeds_mean_and_latency():
    decision = spec.load()["decision"]
    ok = evaluate.decide([_seed(1, 0.01, 0.002), _seed(2, 0.008, 0.001), _seed(3, 0.002, -0.001)], decision)
    assert ok["adopted"] and ok["n_ci_low_positive"] == 2 and ok["hr10_gate_met"]
    one = evaluate.decide([_seed(1, 0.01, 0.002), _seed(2, 0.008, -0.001), _seed(3, 0.002, -0.001)], decision)
    assert not one["adopted"]
    slow = evaluate.decide([_seed(1, 0.01, 0.002, p95=60.0), _seed(2, 0.008, 0.001)], decision)
    assert not slow["adopted"] and not slow["latency_ok"]
    unmeasured = evaluate.decide([_seed(1, 0.01, 0.002, p95=None), _seed(2, 0.008, 0.001, p95=None)], decision)
    assert unmeasured["significant"] and not unmeasured["adopted"] and unmeasured["latency_measured_seeds"] == 0


def test_paired_comparisons_use_query_ids():
    a = evaluate.SystemResult("v2_frozen", "v2_reference", None, {"q1": 1, "q2": None, "q3": 20}, {})
    b = evaluate.SystemResult("v3", "serve", 2025, {"q1": 1, "q2": 2, "q3": 5}, {})
    out = evaluate.compare_all([a, b], spec.load(), mainline="v3")
    assert out["vs_reference"]["v3"]["HR@10"]["diff"] == pytest.approx(2 / 3)
    assert "v3" not in out["mainline_vs"]


def test_test_split_is_refused_without_the_freeze():
    with pytest.raises(PermissionError):
        evaluate.evaluate_controls([], spec.load(), "test")


def test_unfrozen_test_records_are_refused():
    record = {"run_id": "ws9-test-x", "workstream": "WS9", "split": "test", "protocol": "A", "history_len": 50,
              "seed": 2025, "metrics": {"HR@10": 0.1}, "config_sha256": "x", "artifact_dir": "v3/eval/test/x"}
    with pytest.raises(contracts.ContractError, match="frozen"):
        contracts.validate_run_record(record)
    contracts.validate_run_record({**record, "frozen": True})


# ---------------------------------------------------------------- the one-time guard

def test_test_once_guard_refuses_unfrozen_and_repeated_runs(tmp_path, monkeypatch):
    from mmrr.v3.commands import test_once

    with pytest.raises(PermissionError, match="not a frozen record"):
        test_once.guard({"frozen": False}, tmp_path / "f.json", rehearse=True, verify_artifacts=False)
    record = {"frozen": True, "sha256": "x"}
    local = tmp_path / "out" / "frozen_v3.json"
    monkeypatch.setattr(freeze, "output_path", lambda: local)
    with pytest.raises(PermissionError, match="freeze on this machine"):
        test_once.guard(record, tmp_path / "f.json", rehearse=False, verify_artifacts=False)
    local.parent.mkdir(parents=True)
    local.write_text(json.dumps(record))
    runs = tmp_path / "runs"
    runs.mkdir()
    (runs / "ws9-test-v3-mainline.json").write_text("{}")
    monkeypatch.setattr(paths, "RUNS_DIR", runs)
    with pytest.raises(PermissionError, match="already evaluated"):
        test_once.guard(record, tmp_path / "f.json", rehearse=False, verify_artifacts=False)


def test_v2_test_reference_stays_locked():
    from mmrr.v3.eval import metrics

    with pytest.raises(PermissionError):
        metrics.v2_reference_ranks("test")


def test_bench_bundle_ships_only_served_files():
    from mmrr.v3.commands.bench_bundle import skip

    assert skip("artifacts/ws4/user_model_ws3_v2_s2025", "fold0/model.pt")
    assert not skip("artifacts/ws4/user_model_ws3_v2_s2025", "full/model.pt")
    assert skip("artifacts/ws5/prerank_v2_s2025", "train/fold0_scores.npz")
    assert not skip("artifacts/ws5/prerank_v2_s2025", "model_full.pt")
    assert not skip("artifacts/ws6/ranker_v2_s2025", "MANIFEST.json")     # verified as a whole when loaded
    assert not skip("artifacts/ws3/vectors_aligned", "fold3/vectors.npy")


def test_grouped_splits_by_history_length_and_target_frequency():
    import numpy as np
    import pandas as pd

    class FakeItems:
        ids = np.array([1, 2, 3])
        train = np.array([0, 5, 500, 0])

        def rows(self, items):
            items = np.asarray(items)
            return np.array([int(np.searchsorted(self.ids, i)) if i in self.ids else 3 for i in items])

        def freq(self, rows):
            return self.train[rows]

    table = pd.DataFrame({"query_id": ["a", "b", "c"], "history": [[1] * 4, [1] * 7, [1] * 20],
                          "target": [1, 2, 3]})
    a = evaluate.SystemResult("a", "x", None, {"a": 1, "b": None, "c": 12}, {})
    b = evaluate.SystemResult("b", "x", None, {"a": None}, {})
    out = evaluate.grouped([a, b], table, FakeItems())
    assert out["history_len"]["4"]["n"] == 1 and out["history_len"]["4"]["a"]["HR@10"] == 1.0
    assert "b" in out["history_len"]["4"] and "b" not in out["history_len"]["6-10"]
    assert out["history_len"]["5"]["n"] == 0
    assert out["target_train_freq"]["0"]["n"] == 1
    assert out["target_train_freq"]["1-10"]["a"]["HR@10"] == 0.0
    assert out["target_train_freq"][">100"]["a"]["HR@10"] == 0.0
    assert sum(g["n"] for g in out["history_len"].values()) == 3


def test_v2_lists_come_from_the_val_rerank_file_only(tmp_path, monkeypatch):
    monkeypatch.setenv("MMRR_SHARED_ROOT", str(tmp_path))
    ref = tmp_path / "seed_outputs" / "v2_reference" / "val_frozen_v2"
    ref.mkdir(parents=True)
    rows = [{"user": "7", "target": 3, "candidates": [1, 2, 3], "scores": [0.1, 0.3, 0.2], "reranked": [2, 3, 1]}]
    (ref / "din_scores.jsonl").write_text("".join(json.dumps(r) + "\n" for r in rows), encoding="utf-8")
    assert evaluate.v2_lists("val", k=2) == {"7": [2, 3]}
    assert evaluate.v2_lists("test") is None
