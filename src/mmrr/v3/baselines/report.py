"""Tables for reports/v3/ws2-baselines.md: tuning summary, final results and paired comparisons."""
from __future__ import annotations

import csv
import json
import re
from pathlib import Path

import numpy as np

from mmrr.artifacts import atomic_path
from mmrr.v3 import contracts, paths
from mmrr.v3.eval import metrics

TUNING_CSV = paths.REPORT_DIR / "ws2-tuning.csv"
TUNING_COLUMNS = ("run_id", "model", "history_len", "point", "params", "best_epoch", "epochs_run", "train_seconds",
                  "HR@10", "NDCG@10", "MRR", "Recall@400")
TUNE_RE = re.compile(r"^ws2-(?P<model>.+)-h(?P<h>\d+)-t(?P<point>\d+)-s(?P<seed>\d+)$")
REPORT_METRICS = ("HR@1", "HR@3", "HR@10", "HR@20", "HR@50", "NDCG@3", "NDCG@10", "MRR", "Recall@100",
                  "Recall@200", "Recall@400")


def tuning_rows(eval_root: Path | None = None) -> list[dict]:
    root = eval_root or paths.stage_dir("eval")
    rows = []
    for path in sorted(root.glob("ws2-*-t*-s*/metrics.json")):
        summary = json.loads(path.read_text(encoding="utf-8"))
        match = TUNE_RE.match(summary["run_id"])
        if not match:
            continue
        m = summary["metrics"]
        rows.append({"run_id": summary["run_id"], "model": summary["model"], "history_len": summary["history_len"],
                     "point": int(match["point"]), "params": json.dumps(summary["config"]["params"], sort_keys=True),
                     "best_epoch": summary.get("best_epoch", ""), "epochs_run": summary.get("epochs_run", ""),
                     "train_seconds": summary.get("train_seconds", ""),
                     **{k: f"{m[k]:.5f}" for k in ("HR@10", "NDCG@10", "MRR", "Recall@400")}})
    return rows


def write_tuning_csv(output: Path = TUNING_CSV, eval_root: Path | None = None) -> list[dict]:
    """Merge local tuning results into the committed CSV (rows only present in the CSV are kept)."""
    merged = {}
    if output.exists():
        with output.open(encoding="utf-8") as stream:
            merged = {row["run_id"]: row for row in csv.DictReader(stream)}
    for row in tuning_rows(eval_root):
        merged[row["run_id"]] = row
    table = sorted(merged.values(), key=lambda r: (r["model"], int(r["history_len"]), int(r["point"])))
    with atomic_path(output) as temp:
        with temp.open("w", encoding="utf-8", newline="") as stream:
            writer = csv.DictWriter(stream, fieldnames=TUNING_COLUMNS)
            writer.writeheader()
            writer.writerows(table)
    return table


def best_points(table: list[dict], metric: str = "NDCG@10") -> dict[str, dict]:
    best = {}
    for row in table:
        if row["model"] not in best or float(row[metric]) > float(best[row["model"]][metric]):
            best[row["model"]] = row
    return best


def final_records(runs_dir: Path | None = None) -> list[dict]:
    return [r for r in contracts.load_run_records(runs_dir) if r["workstream"] == "WS2"]


def results_table(records: list[dict], columns=REPORT_METRICS) -> str:
    """Markdown: one row per (model, history) with the mean over seeds and the seed spread of HR@10."""
    groups: dict[tuple, list[dict]] = {}
    for record in records:
        groups.setdefault((record["model"], record["history_len"]), []).append(record)
    head = "| 模型 | 历史 | 种子数 | " + " | ".join(columns) + " |"
    lines = [head, "|" + "---|" * (3 + len(columns))]
    order = sorted(groups, key=lambda k: (-k[1], -np.mean([r["metrics"]["NDCG@10"] for r in groups[k]])))
    for model, h in order:
        group = groups[(model, h)]
        cells = []
        for col in columns:
            values = np.array([r["metrics"][col] for r in group])
            pct = col.startswith(("HR", "Recall"))
            mean = values.mean() * (100 if pct else 1)
            sd = values.std(ddof=1) * (100 if pct else 1) if len(values) > 1 else 0.0
            fmt = "{:.2f}" if pct else "{:.4f}"
            cells.append(fmt.format(mean) + (f" ± {fmt.format(sd)}" if len(values) > 1 and col in ("HR@10", "NDCG@10")
                                             else ""))
        lines.append(f"| {model} | {h} | {len(group)} | " + " | ".join(cells) + " |")
    return "\n".join(lines)


def ranks_of(run_id: str) -> dict[str, int | None]:
    return metrics.read_ranks(paths.stage_dir("eval", run_id) / "ranks.jsonl")


def paired(baseline_run: str, variant_run: str, metric_names=("HR@10", "NDCG@10", "Recall@400"),
           samples: int = 2000) -> dict[str, dict]:
    a, b = ranks_of(baseline_run), ranks_of(variant_run)
    return {m: metrics.paired_bootstrap(a, b, m, samples) for m in metric_names}


def versus_v2(run_id: str, metric_names=("HR@10", "NDCG@10", "Recall@400"), samples: int = 2000) -> dict[str, dict]:
    variant = metrics.by_user(ranks_of(run_id))
    baseline = metrics.v2_reference_ranks("val")
    return {m: metrics.paired_bootstrap(baseline, variant, m, samples) for m in metric_names}


def fmt_interval(result: dict, pct: bool) -> str:
    scale = 100 if pct else 1
    f = "{:+.2f}" if pct else "{:+.4f}"
    return f"{f.format(result['diff'] * scale)} [{f.format(result['ci_low'] * scale)}, {f.format(result['ci_high'] * scale)}]"


def tuning_markdown(table: list[dict]) -> str:
    """Marks the point whose parameters equal the final config in configs/v3/baselines.json."""
    lines = ["| 模型 | 点 | 改动（相对基准） | 最佳轮 | HR@10 | NDCG@10 | Recall@400 |", "|---|---|---|---|---|---|---|"]
    from mmrr.v3.baselines import runner

    cfg = runner.load_file()
    for row in table:
        grid = cfg["grids"].get(row["model"])
        point = int(row["point"])
        change = json.dumps(grid["points"][point], ensure_ascii=False) if grid and point < len(grid["points"]) else ""
        chosen = json.loads(row["params"]) == cfg["models"][row["model"]]
        mark = " **(选中)**" if chosen else ""
        lines.append(f"| {row['model']} | t{point:02d}{mark} | {change or '基准'} | {row['best_epoch']} | "
                     f"{float(row['HR@10']) * 100:.2f}% | {float(row['NDCG@10']):.4f} | "
                     f"{float(row['Recall@400']) * 100:.2f}% |")
    return "\n".join(lines)


def comparison_markdown(pairs: list[tuple[str, str, str]], metric_names=("HR@10", "NDCG@10", "Recall@400"),
                        v2: bool = False) -> str:
    """pairs = (label, baseline_run, variant_run); with ``v2`` the baseline is frozen V2 (by user)."""
    head = "| 对比 | " + " | ".join(f"Δ{m} [95% CI]" for m in metric_names) + " |"
    lines = [head, "|---|" + "---|" * len(metric_names)]
    for label, base, variant in pairs:
        result = versus_v2(variant, metric_names) if v2 else paired(base, variant, metric_names)
        cells = [fmt_interval(result[m], m.startswith(("HR", "Recall"))) +
                 (" ✓" if result[m]["ci_low"] > 0 else (" ✗" if result[m]["ci_high"] < 0 else ""))
                 for m in metric_names]
        lines.append(f"| {label} | " + " | ".join(cells) + " |")
    return "\n".join(lines)
