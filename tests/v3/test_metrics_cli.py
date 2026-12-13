import json

import pytest

from mmrr.v3 import cli
from mmrr.v3.eval import leaderboard, metrics


def test_hr_ndcg_mrr():
    ranks = [1, 3, None, 11]
    assert metrics.hr(ranks, 10) == 0.5
    assert metrics.ndcg(ranks, 10) == pytest.approx((1 + 0.5) / 4)
    assert metrics.mrr(ranks) == pytest.approx((1 + 1 / 3 + 1 / 11) / 4)


def test_paired_bootstrap_detects_clear_gain_and_requires_same_queries():
    base = {str(i): None for i in range(400)}
    better = {str(i): (1 if i % 2 else None) for i in range(400)}
    result = metrics.paired_bootstrap(base, better, "HR@10", samples=500)
    assert result["diff"] == pytest.approx(0.5) and result["significant"]
    assert metrics.seed_rule([result, result, {"ci_low": -0.1}])
    with pytest.raises(ValueError):
        metrics.paired_bootstrap(base, {"x": 1})


def test_v2_test_ranks_are_guarded():
    with pytest.raises(PermissionError):
        metrics.v2_reference_ranks("test")


def test_leaderboard_build(tmp_path):
    runs = tmp_path / "runs"
    runs.mkdir()
    for name, value in (("a", 0.10), ("b", 0.12)):
        (runs / f"{name}.json").write_text(json.dumps({
            "run_id": name, "workstream": "WS2", "split": "val", "protocol": "A", "history_len": 50,
            "seed": 2025, "metrics": {"HR@10": value}, "config_sha256": "h", "artifact_dir": "x"}))
    out = tmp_path / "lb.csv"
    assert leaderboard.build(runs, out) == 2
    lines = out.read_text().splitlines()
    assert lines[0].startswith("run_id,") and lines[1].startswith("b,")


def test_cli_discovers_commands():
    found = cli.discover()
    assert {"v3-prepare-queries", "v3-leaderboard", "v3-compare"} <= set(found)
    cli.parser(found)
