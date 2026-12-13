import json

import numpy as np
import pytest

from mmrr.v3 import contracts, paths


def test_vectors_roundtrip(tmp_path):
    ids = np.array([3, 1, 2])
    vec = np.random.default_rng(0).normal(size=(3, 4))
    contracts.write_vectors(tmp_path / "v", ids, vec, {"name": "toy", "source": "test"})
    got_ids, got_vec, meta = contracts.read_vectors(tmp_path / "v")
    assert got_ids.tolist() == [3, 1, 2] and got_vec.dtype == np.float32 and meta["dim"] == 4


def test_vectors_refuse_bad_input(tmp_path):
    with pytest.raises(contracts.ContractError):
        contracts.write_vectors(tmp_path / "v", [1, 1], np.zeros((2, 2)), {"name": "x", "source": "y"})
    with pytest.raises(contracts.ContractError):
        contracts.write_vectors(tmp_path / "w", [1, 2], np.full((2, 2), np.nan), {"name": "x", "source": "y"})


def test_semantic_ids_range(tmp_path):
    contracts.write_semantic_ids(tmp_path / "s", [1, 2], [[0, 255, 3], [1, 2, 3]], {"codebook_size": 256})
    _, codes, meta = contracts.read_semantic_ids(tmp_path / "s")
    assert codes.dtype == np.int16 and meta["levels"] == 3
    with pytest.raises(contracts.ContractError):
        contracts.write_semantic_ids(tmp_path / "t", [1], [[256, 0, 0]], {"codebook_size": 256})


def test_candidate_rows_validate_alignment_and_target_rank():
    row = contracts.candidate_row("u__3", "u", [1, 2], 9, [5, 9, 7], [0.3, 0.2, 0.1], "test",
                                  route_scores={"seq": [0.3, 0.2, None]})
    assert row["target_rank"] == 2
    bad = dict(row, route_scores={"seq": [1.0]})
    with pytest.raises(contracts.ContractError):
        contracts.validate_candidate_row(bad)
    with pytest.raises(contracts.ContractError):
        contracts.validate_candidate_row(dict(row, candidates=[5, 5, 7]))


def test_slate_and_score_rows():
    contracts.validate_slate_row({"query_id": "q", "user": "u", "items": [1, 2], "scores": [1, 0],
                                  "sources": ["seq", "explore"], "fallback_level": 0})
    with pytest.raises(contracts.ContractError):
        contracts.validate_score_row({"query_id": "q", "candidates": [1], "scores": [1],
                                      "task_scores": {"like": [1, 2]}})


def run(**kw):
    base = {"run_id": "ws4-test", "workstream": "WS4", "split": "val", "protocol": "A", "history_len": 50,
            "seed": 2025, "metrics": {"HR@10": 0.12}, "config_sha256": "abc", "artifact_dir": "user_model/x"}
    return {**base, **kw}


def test_run_records_unique_relative_and_no_unfrozen_test(tmp_path):
    contracts.save_run_record(run(), tmp_path)
    with pytest.raises(contracts.ContractError):
        contracts.save_run_record(run(), tmp_path)
    with pytest.raises(contracts.ContractError):
        contracts.save_run_record(run(run_id="t", split="test"), tmp_path)
    with pytest.raises(contracts.ContractError):
        contracts.save_run_record(run(run_id="abs", artifact_dir="/abs/path"), tmp_path)
    assert [r["run_id"] for r in contracts.load_run_records(tmp_path)] == ["ws4-test"]


def test_publish_copies_with_manifest(tmp_path, monkeypatch):
    monkeypatch.setenv("MMRR_SHARED_ROOT", str(tmp_path / "shared"))
    local = tmp_path / "local"
    local.mkdir()
    (local / "a.txt").write_text("x")
    target = contracts.publish(local, "WS4", "run1", "toy")
    contracts.verify_published(target)
    assert json.loads((target / "MANIFEST.json").read_text())["files"].keys() == {"a.txt"}
    with pytest.raises(contracts.ContractError):
        contracts.publish(local, "WS4", "run1")


def test_committed_run_records_are_valid():
    records = contracts.load_run_records(paths.RUNS_DIR)
    assert any(r["run_id"] == "v2-frozen-val" for r in records)
