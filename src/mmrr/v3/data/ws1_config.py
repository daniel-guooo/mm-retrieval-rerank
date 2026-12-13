"""WS1 config schema (configs/v3/data.json) and the local / published locations of WS1 outputs.

Local outputs live under ``$MMRR_OUTPUT_ROOT/v3/`` (design doc 3.5); downstream threads read the
published copies under ``$MMRR_SHARED_ROOT/artifacts/ws1/<name>/`` (checked with ``verify_published``).
"""
from __future__ import annotations

from pathlib import Path

from mmrr.v3 import contracts, paths
from mmrr.v3.config import load_config, validate

WORKSTREAM = "WS1"

SCHEMA = {
    "subset_dir": str,
    "official_50k_dir": str,
    "official_100k_dir": str,
    "kuairand_dir": str,
    "tz_offset_hours": int,
    "temporal": {"val_quantile": float, "test_quantile": float, "history_len": int, "folds": int, "seed": int},
    "kuairand": {
        "train_logs": [str],
        "test_first_date": int,
        "drop_exact_duplicates": bool,
        "duration_buckets": int,
        "history_len": int,
        "folds": int,
        "seed": int,
        "expected": {"users": int, "standard_rows": int, "random_rows": int,
                     "videos_readme_text": int, "videos_readme_table": int},
    },
}

DEFAULT_CONFIG = paths.CONFIG_DIR / "data.json"

# Published artifact names (artifacts/ws1/<name>/).
ARTIFACTS = {"id_map": "id_map", "item_table": "item_table", "temporal": "temporal_split",
             "kuairand": "kuairand_pure"}


def _strip_comments(value):
    if isinstance(value, dict):
        return {k: _strip_comments(v) for k, v in value.items() if not str(k).startswith("_")}
    if isinstance(value, list):
        return [_strip_comments(v) for v in value]
    return value


def load(path: Path | None = None) -> dict:
    raw = load_config(path or DEFAULT_CONFIG)
    cfg = _strip_comments(raw)
    return validate(cfg, SCHEMA, str(path or DEFAULT_CONFIG))


def id_map_dir() -> Path:
    return paths.stage_dir("data") / "id_map"


def item_table_dir() -> Path:
    return paths.stage_dir("items") / "item_table"


def temporal_dir() -> Path:
    return paths.stage_dir("data") / "temporal"


def kuairand_dir() -> Path:
    return paths.stage_dir("data") / "kuairand"


def resolve(kind: str, local: Path | None = None) -> Path:
    """Local output if present, otherwise the verified published copy."""
    defaults = {"id_map": id_map_dir, "item_table": item_table_dir, "temporal": temporal_dir,
                "kuairand": kuairand_dir}
    directory = local or defaults[kind]()
    if (directory / "meta.json").is_file():
        return directory
    published = paths.artifact_dir(WORKSTREAM, ARTIFACTS[kind])
    if not (published / "MANIFEST.json").is_file():
        raise FileNotFoundError(f"No {kind} output at {directory} and nothing published at {published}")
    contracts.verify_published(published)
    return published
