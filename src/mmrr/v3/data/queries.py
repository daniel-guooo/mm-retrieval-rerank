"""Protocol A query tables (design doc 3.3): every training position plus val/test targets.

- train: one query per position of every training user (prefix -> next item),
  ``query_id = user__prefix_end``, five user-level folds (seed 2025) used for cross-fitting;
- val/test: the official HaNoRec users, target = last item, history = previous items
  (at most ``history_len``); a second table with ``short_history_len`` matches V2 inputs.
"""
from __future__ import annotations

from pathlib import Path

import pandas as pd

from mmrr.artifacts import new_directory, save_json, sha256
from mmrr.data.prefixes import user_folds
from mmrr.v3 import contracts
from mmrr.v3.config import sidecar

SCHEMA = {"dataset": str, "history_len": int, "short_history_len": int, "folds": int, "seed": int}
DEFAULT = {"dataset": "microlens", "history_len": 50, "short_history_len": 5, "folds": 5, "seed": 2025}


def read_split(data_root: Path, dataset: str, split: str) -> list[tuple[str, list[int]]]:
    source = Path(data_root) / dataset / f"{split}.tsv"
    rows, seen = [], set()
    with source.open(encoding="utf-8-sig") as stream:
        for line_no, line in enumerate(stream, 1):
            if not line.strip():
                continue
            user, _, items = line.rstrip("\n").partition("\t")
            user = user.strip()
            if not user or user in seen:
                raise ValueError(f"{source}:{line_no}: empty or duplicate user")
            seen.add(user)
            rows.append((user, [int(v) for v in items.split()]))
    return rows


def fold_assignment(users, folds: int, seed: int) -> dict[str, int]:
    return {user: index for index, group in enumerate(user_folds(users, folds, seed)) for user in group}


def train_queries(observations, history_len: int, folds: int, seed: int) -> pd.DataFrame:
    assignment = fold_assignment([u for u, _ in observations], folds, seed)
    records = []
    for user, items in observations:
        for end in range(1, len(items)):
            records.append((f"{user}__{end}", user, "train", assignment[user], end,
                            items[max(0, end - history_len):end], items[end], end))
    return pd.DataFrame.from_records(records, columns=contracts.QUERY_COLUMNS)


def holdout_queries(observations, split: str, history_len: int) -> pd.DataFrame:
    records = []
    for user, items in observations:
        if len(items) < 2:
            continue
        end = len(items) - 1
        records.append((f"{user}__{end}", user, split, -1, end, items[max(0, end - history_len):end],
                        items[end], end))
    return pd.DataFrame.from_records(records, columns=contracts.QUERY_COLUMNS)


def check_disjoint(splits: dict[str, list[tuple[str, list[int]]]]) -> None:
    users = {name: {u for u, _ in rows} for name, rows in splits.items()}
    names = list(users)
    for i, a in enumerate(names):
        for b in names[i + 1:]:
            if users[a] & users[b]:
                raise ValueError(f"users shared between {a} and {b}")


def build(data_root: Path, cfg: dict) -> dict[str, pd.DataFrame]:
    splits = {s: read_split(data_root, cfg["dataset"], s) for s in contracts.SPLITS}
    check_disjoint(splits)
    h, short = cfg["history_len"], cfg["short_history_len"]
    return {
        "train": train_queries(splits["train"], h, cfg["folds"], cfg["seed"]),
        "val": holdout_queries(splits["val"], "val", h),
        "test": holdout_queries(splits["test"], "test", h),
        f"val_h{short}": holdout_queries(splits["val"], "val", short),
        f"test_h{short}": holdout_queries(splits["test"], "test", short),
    }


def export(data_root: Path, output: Path, cfg: dict) -> dict:
    tables = build(data_root, cfg)
    with new_directory(output) as stage:
        counts = {}
        for name, frame in tables.items():
            split = name.split("_")[0]
            limit = cfg["history_len"] if name in contracts.SPLITS else cfg["short_history_len"]
            contracts.write_queries(frame, stage / f"{name}.parquet", split, limit)
            counts[name] = int(len(frame))
        train = tables["train"]
        meta = {**contracts.provenance(), **sidecar(cfg), "counts": counts,
                "train_users": int(train["user"].nunique()),
                "fold_queries": {str(k): int(v) for k, v in train["fold"].value_counts().sort_index().items()},
                "truncated_val_users": int((tables["val"]["full_history_len"] > cfg["history_len"]).sum()),
                "source_sha256": {f"{s}.tsv": sha256(Path(data_root) / cfg["dataset"] / f"{s}.tsv")
                                  for s in contracts.SPLITS},
                "files": {f"{n}.parquet": sha256(stage / f"{n}.parquet") for n in tables}}
        save_json(stage / "meta.json", meta)
    return meta
