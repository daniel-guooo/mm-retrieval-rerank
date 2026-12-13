"""Every V3 path comes from here. No absolute paths in code or artifacts.

Environment variables (all optional):
    MMRR_DATA_ROOT    raw data, contains microlens/, microlens_official/, kuairand/
    MMRR_OUTPUT_ROOT  machine-local outputs; V3 writes under <root>/v3/
    MMRR_SHARED_ROOT  shared store that outlives one machine (in project threads:
                      /mnt/project-files/v3). Published artifacts go to <root>/artifacts/.
"""
from __future__ import annotations

import os
from pathlib import Path

from mmrr import paths as base

REPO_ROOT = base.REPO_ROOT
DATA_ROOT = base.DATA_ROOT
OUTPUT_ROOT = base.OUTPUT_ROOT
V3_OUTPUT = OUTPUT_ROOT / "v3"
CONFIG_DIR = REPO_ROOT / "configs" / "v3"
REPORT_DIR = REPO_ROOT / "reports" / "v3"
RUNS_DIR = REPORT_DIR / "runs"
LEADERBOARD = REPORT_DIR / "leaderboard.csv"

STAGES = ("data", "items", "user_model", "retrieval", "prerank", "ranker", "slate", "eval", "feedback")


def shared_root() -> Path | None:
    value = os.environ.get("MMRR_SHARED_ROOT")
    if value:
        return Path(value).expanduser().resolve()
    default = Path("/mnt/project-files/v3")
    return default if default.is_dir() else None


def stage_dir(stage: str, run_id: str | None = None) -> Path:
    if stage not in STAGES:
        raise ValueError(f"Unknown stage {stage!r}; choose {STAGES}")
    directory = V3_OUTPUT / stage
    return directory / run_id if run_id else directory


def queries_dir() -> Path:
    return stage_dir("data") / "queries"


def clip_cache_dir() -> Path:
    return base.emb_dir("microlens")


def artifact_dir(workstream: str, name: str) -> Path:
    root = shared_root()
    if root is None:
        raise FileNotFoundError("No shared store: set MMRR_SHARED_ROOT")
    return root / "artifacts" / workstream.lower() / name
