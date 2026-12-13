"""v3-data-card: render reports/v3/ws1-data.md from the WS1 outputs."""
from __future__ import annotations

from pathlib import Path

from mmrr.v3 import paths
from mmrr.v3.data import datacard, ws1_config

NAME = "v3-data-card"
HELP = "write the WS1 data card (reports/v3/ws1-data.md) from the WS1 outputs"


def add_arguments(p):
    p.add_argument("--output", type=Path, default=paths.REPORT_DIR / "ws1-data.md")


def run(args):
    text = datacard.render(ws1_config.resolve("id_map"), ws1_config.resolve("item_table"),
                           ws1_config.resolve("temporal"), ws1_config.resolve("kuairand"),
                           {k: f"artifacts/ws1/{v}" for k, v in ws1_config.ARTIFACTS.items()})
    args.output.write_text(text, encoding="utf-8")
    print(args.output)
