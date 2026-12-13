"""reports/v3/leaderboard.csv, rebuilt from the committed run records in reports/v3/runs/.

Never edited by hand. On a merge conflict in leaderboard.csv, rerun ``v3-leaderboard``.
"""
from __future__ import annotations

import csv
from pathlib import Path

from mmrr.artifacts import atomic_path
from mmrr.v3 import contracts, paths

COLUMNS = ("run_id", "workstream", "split", "protocol", "history_len", "seed", "Recall@400", "HR@10",
           "NDCG@10", "MRR", "coverage@10", "ILD@10", "lowfreq_HR@10", "p95_ms", "config_sha256",
           "artifact_dir")
METRIC_COLUMNS = COLUMNS[6:14]


def rows(records: list[dict]) -> list[dict]:
    out = []
    for record in records:
        metrics = record["metrics"]
        row = {key: record.get(key) for key in COLUMNS if key not in METRIC_COLUMNS}
        for key in METRIC_COLUMNS:
            value = metrics.get(key)
            row[key] = "" if value is None else (f"{value:.5f}" if key != "p95_ms" else f"{value:.2f}")
        out.append(row)
    order = {"test": 0, "val": 1, "train": 2}
    return sorted(out, key=lambda r: (order.get(r["split"], 3), r["protocol"],
                                      -float(r["HR@10"] or -1), r["run_id"]))


def build(runs_dir: Path | None = None, output: Path | None = None) -> int:
    table = rows(contracts.load_run_records(runs_dir))
    target = output or paths.LEADERBOARD
    with atomic_path(target) as temp:
        with temp.open("w", encoding="utf-8", newline="") as stream:
            writer = csv.DictWriter(stream, fieldnames=COLUMNS)
            writer.writeheader()
            writer.writerows(table)
    return len(table)
