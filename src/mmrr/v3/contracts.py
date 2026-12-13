"""V3 file contracts (design doc section 4): writers, readers and validators.

Rules shared by every format:
- files store item ids and relative names only, never machine paths;
- fields may be added, never renamed or removed;
- every directory artifact carries a ``meta.json`` with the resolved config and hashes.
"""
from __future__ import annotations

import json
import math
import shutil
from datetime import datetime, timezone
from pathlib import Path
from typing import Iterable, Iterator, Mapping

import numpy as np

from mmrr.artifacts import save_json, sha256
from mmrr.io import git_commit, read_jsonl, write_jsonl
from mmrr.v3 import SCHEMA_VERSION
from mmrr.v3 import paths

SPLITS = ("train", "val", "test")
PROTOCOLS = ("A", "B", "C")


class ContractError(ValueError):
    pass


def _fail(message: str) -> None:
    raise ContractError(message)


def now() -> str:
    return datetime.now(timezone.utc).isoformat(timespec="seconds")


def provenance() -> dict:
    return {"schema_version": SCHEMA_VERSION, "git_commit": git_commit(), "created_at": now()}


# ---------------------------------------------------------------- queries (parquet)

QUERY_COLUMNS = ("query_id", "user", "split", "fold", "prefix_end", "history", "target", "full_history_len")


def validate_queries(frame, split: str, history_len: int) -> None:
    missing = [c for c in QUERY_COLUMNS if c not in frame.columns]
    if missing:
        _fail(f"queries[{split}]: missing columns {missing}")
    if split not in SPLITS:
        _fail(f"unknown split {split!r}")
    if not frame["query_id"].is_unique:
        _fail(f"queries[{split}]: duplicate query_id")
    if (frame["split"] != split).any():
        _fail(f"queries[{split}]: rows from another split")
    lengths = frame["history"].map(len)
    if (lengths < 1).any() or (lengths > history_len).any():
        _fail(f"queries[{split}]: history length outside 1..{history_len}")
    if split == "train":
        if not frame["fold"].between(0, 4).all():
            _fail("queries[train]: fold must be 0..4")
    elif (frame["fold"] != -1).any() or not frame["user"].is_unique:
        _fail(f"queries[{split}]: expected fold -1 and one query per user")
    if (frame["full_history_len"] < lengths).any():
        _fail(f"queries[{split}]: full_history_len shorter than history")


def write_queries(frame, path: Path, split: str, history_len: int) -> None:
    validate_queries(frame, split, history_len)
    path.parent.mkdir(parents=True, exist_ok=True)
    frame.to_parquet(path, index=False)


def read_queries(path: Path, split: str | None = None, history_len: int = 50):
    import pandas as pd

    frame = pd.read_parquet(path)
    frame["history"] = frame["history"].map(lambda values: [int(v) for v in values])
    if split is not None:
        validate_queries(frame, split, history_len)
    return frame


# ---------------------------------------------------------------- item vectors

def validate_item_ids(item_ids: np.ndarray) -> None:
    if item_ids.ndim != 1 or not np.issubdtype(item_ids.dtype, np.integer):
        _fail("item_ids must be a 1-D integer array")
    if len(np.unique(item_ids)) != len(item_ids):
        _fail("item_ids must be unique")


def write_vectors(directory: Path, item_ids, vectors, meta: Mapping) -> None:
    """vectors/<name>[/fold{k}]/ = item_ids.npy (N,) int64 + vectors.npy (N, d) float32 + meta.json."""
    item_ids = np.asarray(item_ids, dtype=np.int64)
    vectors = np.asarray(vectors, dtype=np.float32)
    validate_item_ids(item_ids)
    if vectors.ndim != 2 or len(vectors) != len(item_ids):
        _fail("vectors must be (N, d) aligned with item_ids")
    if not np.isfinite(vectors).all():
        _fail("vectors contain NaN or inf")
    for key in ("name", "source"):
        if key not in meta:
            _fail(f"vector meta needs {key!r}")
    directory.mkdir(parents=True, exist_ok=True)
    np.save(directory / "item_ids.npy", item_ids)
    np.save(directory / "vectors.npy", vectors)
    save_json(directory / "meta.json", {**provenance(), **meta, "n_items": int(len(item_ids)),
                                        "dim": int(vectors.shape[1]),
                                        "sha256": {"item_ids.npy": sha256(directory / "item_ids.npy"),
                                                   "vectors.npy": sha256(directory / "vectors.npy")}})


def read_vectors(directory: Path) -> tuple[np.ndarray, np.ndarray, dict]:
    item_ids = np.load(directory / "item_ids.npy")
    vectors = np.load(directory / "vectors.npy")
    meta = json.loads((directory / "meta.json").read_text(encoding="utf-8"))
    validate_item_ids(item_ids)
    if len(vectors) != len(item_ids):
        _fail(f"{directory}: vectors and item_ids differ in length")
    return item_ids, vectors, meta


# ---------------------------------------------------------------- semantic ids

def write_semantic_ids(directory: Path, item_ids, codes, meta: Mapping) -> None:
    """semantic_ids/<name>/ = item_ids.npy + codes.npy (N, levels) int16 + meta.json."""
    item_ids = np.asarray(item_ids, dtype=np.int64)
    codes = np.asarray(codes)
    validate_item_ids(item_ids)
    if codes.ndim != 2 or len(codes) != len(item_ids):
        _fail("codes must be (N, levels) aligned with item_ids")
    codebook = int(meta.get("codebook_size", 256))
    if codes.min() < 0 or codes.max() >= codebook:
        _fail(f"codes must lie in [0, {codebook})")
    directory.mkdir(parents=True, exist_ok=True)
    np.save(directory / "item_ids.npy", item_ids)
    np.save(directory / "codes.npy", codes.astype(np.int16))
    save_json(directory / "meta.json", {**provenance(), **meta, "n_items": int(len(item_ids)),
                                        "levels": int(codes.shape[1]), "codebook_size": codebook})


def read_semantic_ids(directory: Path) -> tuple[np.ndarray, np.ndarray, dict]:
    item_ids = np.load(directory / "item_ids.npy")
    codes = np.load(directory / "codes.npy")
    meta = json.loads((directory / "meta.json").read_text(encoding="utf-8"))
    validate_item_ids(item_ids)
    return item_ids, codes, meta


# ---------------------------------------------------------------- candidate pools

CANDIDATE_REQUIRED = ("query_id", "user", "history", "target", "candidates", "scores", "pool_version")


def target_rank(items, target) -> int | None:
    if target is None:
        return None
    for position, item in enumerate(items, 1):
        if item == target:
            return position
    return None


def validate_candidate_row(row: Mapping) -> None:
    missing = [k for k in CANDIDATE_REQUIRED if k not in row]
    if missing:
        _fail(f"candidate row {row.get('query_id')}: missing {missing}")
    candidates, scores = row["candidates"], row["scores"]
    if len(candidates) != len(scores):
        _fail(f"candidate row {row['query_id']}: candidates and scores differ in length")
    if len(set(candidates)) != len(candidates):
        _fail(f"candidate row {row['query_id']}: duplicate candidates")
    if any(not math.isfinite(float(s)) for s in scores):
        _fail(f"candidate row {row['query_id']}: non-finite score")
    for field in ("route_scores", "route_ranks"):
        for route, values in (row.get(field) or {}).items():
            if len(values) != len(candidates):
                _fail(f"candidate row {row['query_id']}: {field}[{route}] not aligned with candidates")
    if "target_rank" in row and row["target_rank"] != target_rank(candidates, row["target"]):
        _fail(f"candidate row {row['query_id']}: target_rank inconsistent")


def candidate_row(query_id: str, user: str, history, target, candidates, scores, pool_version: str,
                  route_scores=None, route_ranks=None) -> dict:
    row = {"query_id": query_id, "user": user, "history": [int(i) for i in history],
           "target": None if target is None else int(target),
           "candidates": [int(i) for i in candidates], "scores": [round(float(s), 6) for s in scores],
           "pool_version": pool_version, "target_rank": target_rank(candidates, target)}
    if route_scores is not None:
        row["route_scores"] = route_scores
    if route_ranks is not None:
        row["route_ranks"] = route_ranks
    validate_candidate_row(row)
    return row


def write_rows(path: Path, rows: Iterable[Mapping], validator=None) -> int:
    def checked():
        for row in rows:
            if validator is not None:
                validator(row)
            yield row
    return write_jsonl(path, checked())


def read_rows(path: Path, validator=None) -> Iterator[dict]:
    for row in read_jsonl(path):
        if validator is not None:
            validator(row)
        yield row


# ---------------------------------------------------------------- scores and slates

def validate_score_row(row: Mapping) -> None:
    for key in ("query_id", "candidates", "scores"):
        if key not in row:
            _fail(f"score row: missing {key}")
    if len(row["candidates"]) != len(row["scores"]):
        _fail(f"score row {row['query_id']}: candidates and scores differ in length")
    for task, values in (row.get("task_scores") or {}).items():
        if len(values) != len(row["candidates"]):
            _fail(f"score row {row['query_id']}: task_scores[{task}] not aligned")


def validate_slate_row(row: Mapping) -> None:
    for key in ("query_id", "user", "items", "scores", "sources", "fallback_level"):
        if key not in row:
            _fail(f"slate row: missing {key}")
    if not (len(row["items"]) == len(row["scores"]) == len(row["sources"])):
        _fail(f"slate row {row['query_id']}: items, scores, sources must align")
    if len(set(row["items"])) != len(row["items"]):
        _fail(f"slate row {row['query_id']}: duplicate items")


# ---------------------------------------------------------------- per-query ranks (evaluation input)

def validate_rank_row(row: Mapping) -> None:
    for key in ("query_id", "target", "rank"):
        if key not in row:
            _fail(f"rank row: missing {key}")
    if row["rank"] is not None and int(row["rank"]) < 1:
        _fail(f"rank row {row['query_id']}: ranks are 1-based")


# ---------------------------------------------------------------- run records (leaderboard source)

RUN_REQUIRED = ("run_id", "workstream", "split", "protocol", "history_len", "seed", "metrics",
                "config_sha256", "artifact_dir")


def validate_run_record(record: Mapping) -> None:
    missing = [k for k in RUN_REQUIRED if k not in record]
    if missing:
        _fail(f"run record: missing {missing}")
    if record["split"] not in SPLITS:
        _fail(f"run record {record['run_id']}: unknown split")
    if record["protocol"] not in PROTOCOLS:
        _fail(f"run record {record['run_id']}: unknown protocol")
    if record["split"] == "test" and not record.get("frozen"):
        _fail(f"run record {record['run_id']}: test results are allowed only for a frozen config")
    if Path(str(record["artifact_dir"])).is_absolute():
        _fail(f"run record {record['run_id']}: artifact_dir must be relative")
    for name, value in record["metrics"].items():
        if value is not None and not math.isfinite(float(value)):
            _fail(f"run record {record['run_id']}: metric {name} not finite")


def save_run_record(record: Mapping, runs_dir: Path | None = None) -> Path:
    """Write reports/v3/runs/<run_id>.json (committed; one file per run, so threads never conflict)."""
    record = {**provenance(), **record}
    validate_run_record(record)
    directory = runs_dir or paths.RUNS_DIR
    target = directory / f"{record['run_id']}.json"
    if target.exists():
        _fail(f"{target} exists; run ids are unique")
    save_json(target, record)
    return target


def load_run_records(runs_dir: Path | None = None) -> list[dict]:
    directory = runs_dir or paths.RUNS_DIR
    records = []
    for path in sorted(directory.glob("*.json")):
        record = json.loads(path.read_text(encoding="utf-8"))
        validate_run_record(record)
        records.append(record)
    return records


# ---------------------------------------------------------------- shared artifact store

def publish(local_dir: Path, workstream: str, name: str, note: str = "") -> Path:
    """Copy a finished artifact directory to the shared store with a checksum manifest.

    Other threads and machines read it from there; local outputs disappear with the machine.
    """
    target = paths.artifact_dir(workstream, name)
    if target.exists():
        _fail(f"{target} exists; publish under a new name")
    staging = target.with_name(f".{target.name}.partial")
    if staging.exists():
        shutil.rmtree(staging)
    shutil.copytree(local_dir, staging)
    files = {str(p.relative_to(staging)).replace("\\", "/"): sha256(p)
             for p in sorted(staging.rglob("*")) if p.is_file()}
    save_json(staging / "MANIFEST.json", {**provenance(), "workstream": workstream, "name": name,
                                          "note": note, "files": files})
    staging.rename(target)
    return target


def verify_published(directory: Path) -> None:
    manifest = json.loads((directory / "MANIFEST.json").read_text(encoding="utf-8"))
    for relative, digest in manifest["files"].items():
        if sha256(directory / relative) != digest:
            _fail(f"{directory}/{relative}: checksum mismatch")
