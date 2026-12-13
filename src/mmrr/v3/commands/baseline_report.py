"""v3-baseline-report: WS2 tuning CSV and markdown tables (final results, paired comparisons)."""
from __future__ import annotations

from mmrr.v3.baselines import report

NAME = "v3-baseline-report"
HELP = "WS2: merge tuning results into reports/v3/ws2-tuning.csv and print report tables"


def add_arguments(p):
    p.add_argument("--no-csv", action="store_true", help="do not rewrite reports/v3/ws2-tuning.csv")


def run(args):
    table = report.write_tuning_csv() if not args.no_csv else report.tuning_rows()
    print("## 调参\n")
    print(report.tuning_markdown(table))
    records = report.final_records()
    if records:
        print("\n## 最终结果（验证集）\n")
        print(report.results_table(records))
