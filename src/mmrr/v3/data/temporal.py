"""Protocol B: global time split of MicroLens with daily buckets (design doc 3.3, 10.1).

Every interaction carries the official timestamp from the WS1 ID map. With the global timestamp
quantiles ``cut_val`` (80%) and ``cut_test`` (90%):

    train: timestamp <  cut_val      val: cut_val <= timestamp < cut_test      test: timestamp >= cut_test

Users are not disjoint across splits (that is the point of a time split). Each interaction with at
least one earlier interaction of the same user is a query: history = that user's earlier items
(oldest first, at most ``history_len``), target = the item. Histories may include earlier
validation-period items for a validation query; they never include anything at or after the
target's timestamp. Fitting uses train-split interactions only. ``target_new`` marks targets never
seen in the training period (new videos for the streaming simulation).
"""
from __future__ import annotations

from pathlib import Path

import numpy as np
import pandas as pd

from mmrr.artifacts import load_json, new_directory, save_json, sha256
from mmrr.v3 import contracts
from mmrr.v3.config import sidecar
from mmrr.v3.data import microlens_official as mo
from mmrr.v3.data.queries import fold_assignment

EXTRA_QUERY_COLUMNS = ("timestamp", "day", "history_last_ts", "target_new", "user_in_train")
INTERACTION_COLUMNS = ("user", "position", "item_id", "timestamp", "day", "split", "split_a")


def cutoffs(timestamps, val_quantile: float, test_quantile: float) -> tuple[int, int]:
    """First timestamps of the validation and test periods (global quantiles of all interactions)."""
    if not 0 < val_quantile < test_quantile < 1:
        raise ValueError("need 0 < val_quantile < test_quantile < 1")
    ordered = np.sort(np.asarray(timestamps, dtype=np.int64))
    n = len(ordered)
    return int(ordered[int(np.floor(val_quantile * n))]), int(ordered[int(np.floor(test_quantile * n))])


def assign_split(timestamps, cut_val: int, cut_test: int) -> np.ndarray:
    ts = np.asarray(timestamps, dtype=np.int64)
    return np.where(ts < cut_val, "train", np.where(ts < cut_test, "val", "test"))


def build(id_map: pd.DataFrame, cfg: dict) -> tuple[dict[str, pd.DataFrame], pd.DataFrame, pd.DataFrame, dict]:
    t = cfg["temporal"]
    cut_val, cut_test = cutoffs(id_map["timestamp"], t["val_quantile"], t["test_quantile"])
    inter = pd.DataFrame({
        "user": id_map["hanorec_user"].astype("string"),
        "position": id_map["position"].astype(np.int32),
        "item_id": id_map["item_id"].astype(np.int64),
        "timestamp": id_map["timestamp"].astype(np.int64),
        "day": id_map["day"].astype(np.int32),
        "split": pd.array(assign_split(id_map["timestamp"], cut_val, cut_test), dtype="string"),
        "split_a": id_map["split"].astype("string"),
    }).sort_values(["user", "position"], kind="stable").reset_index(drop=True)

    train_items = set(inter.loc[inter["split"] == "train", "item_id"].tolist())
    train_users = set(inter.loc[inter["split"] == "train", "user"].tolist())
    h = t["history_len"]
    records = {s: [] for s in contracts.SPLITS}
    for user, group in inter.groupby("user", sort=True):
        items = group["item_id"].tolist()
        stamps = group["timestamp"].tolist()
        days = group["day"].tolist()
        splits = group["split"].tolist()
        for end in range(1, len(items)):
            start = end
            while start > 0 and stamps[start - 1] >= stamps[end]:
                start -= 1  # same-millisecond events are not "before" (none in MicroLens, kept for safety)
            if start == 0:
                continue
            history = items[max(0, start - h):start]
            records[splits[end]].append((f"{user}__{end}", user, splits[end], -1, end, history, items[end], start,
                                         stamps[end], days[end], stamps[start - 1], items[end] not in train_items,
                                         user in train_users))
    columns = list(contracts.QUERY_COLUMNS) + list(EXTRA_QUERY_COLUMNS)
    tables = {s: pd.DataFrame.from_records(rows, columns=columns) for s, rows in records.items()}
    train = tables["train"]
    if len(train):
        folds = fold_assignment(sorted(train["user"].unique()), t["folds"], t["seed"])
        train["fold"] = train["user"].map(folds).astype(np.int64)
    for split, frame in tables.items():
        frame["fold"] = frame["fold"].astype(np.int64)
        validate_temporal_queries(frame, split, cut_val, cut_test, h)

    first_seen = inter.groupby("item_id")["day"].min()
    day_stats = inter.groupby(["day", "split"]).agg(n_interactions=("item_id", "size"), n_users=("user", "nunique"),
                                                    n_items=("item_id", "nunique")).reset_index()
    new_per_day = first_seen.value_counts().rename("n_new_items")
    day_stats["n_new_items"] = day_stats["day"].map(new_per_day).fillna(0).astype(np.int32)
    ordered_days = sorted(inter["day"].unique())
    day_stats["day_index"] = day_stats["day"].map({d: i for i, d in enumerate(ordered_days)}).astype(np.int32)
    day_stats["_order"] = day_stats["split"].map({"train": 0, "val": 1, "test": 2})
    day_stats = day_stats.sort_values(["day", "_order"]).drop(columns="_order").reset_index(drop=True)

    n = len(inter)
    eval_mask = inter["split"] != "train"
    meta = {
        "cut_val_ms": cut_val, "cut_test_ms": cut_test,
        "cut_val_utc": pd.to_datetime(cut_val, unit="ms").isoformat(),
        "cut_test_utc": pd.to_datetime(cut_test, unit="ms").isoformat(),
        "tz_offset_hours": cfg["tz_offset_hours"],
        "interactions": {s: int((inter["split"] == s).sum()) for s in contracts.SPLITS},
        "interaction_share": {s: float((inter["split"] == s).sum() / n) for s in contracts.SPLITS},
        "queries": {s: int(len(f)) for s, f in tables.items()},
        "users": {s: int(inter.loc[inter["split"] == s, "user"].nunique()) for s in contracts.SPLITS},
        "eval_interactions_without_history": int((eval_mask & (inter["position"] == 0)).sum()),
        "eval_targets_new_item": {s: int(tables[s]["target_new"].sum()) for s in ("val", "test")},
        "eval_queries_from_users_without_train": {s: int((~tables[s]["user_in_train"]).sum()) for s in ("val", "test")},
        "train_days": int(inter.loc[inter["split"] == "train", "day"].nunique()),
        "days": {s: [int(inter.loc[inter["split"] == s, "day"].min()), int(inter.loc[inter["split"] == s, "day"].max())]
                 for s in contracts.SPLITS},
        "mixed_days": [int(d) for d, g in day_stats.groupby("day") if len(g) > 1],
    }
    return tables, inter[list(INTERACTION_COLUMNS)], day_stats, meta


def validate_temporal_queries(frame: pd.DataFrame, split: str, cut_val: int, cut_test: int, history_len: int) -> None:
    columns = list(contracts.QUERY_COLUMNS) + list(EXTRA_QUERY_COLUMNS)
    missing = [c for c in columns if c not in frame.columns]
    if missing:
        raise contracts.ContractError(f"temporal[{split}]: missing columns {missing}")
    if not frame["query_id"].is_unique:
        raise contracts.ContractError(f"temporal[{split}]: duplicate query_id")
    if (frame["split"] != split).any():
        raise contracts.ContractError(f"temporal[{split}]: rows from another split")
    ts = frame["timestamp"].to_numpy(dtype=np.int64)
    low, high = {"train": (None, cut_val), "val": (cut_val, cut_test), "test": (cut_test, None)}[split]
    if (low is not None and (ts < low).any()) or (high is not None and (ts >= high).any()):
        raise contracts.ContractError(f"temporal[{split}]: target timestamp outside the split's period")
    if (frame["history_last_ts"].to_numpy(dtype=np.int64) >= ts).any():
        raise contracts.ContractError(f"temporal[{split}]: history reaches the target time (time travel)")
    lengths = frame["history"].map(len)
    if len(frame) and ((lengths < 1).any() or (lengths > history_len).any()):
        raise contracts.ContractError(f"temporal[{split}]: history length outside 1..{history_len}")
    if split == "train":
        if len(frame) and not frame["fold"].between(0, 4).all():
            raise contracts.ContractError("temporal[train]: fold must be 0..4")
    elif (frame["fold"] != -1).any():
        raise contracts.ContractError(f"temporal[{split}]: fold must be -1")


def export(id_map_dir: Path, output: Path, cfg: dict, allow_partial: bool = False) -> dict:
    id_meta = load_json(Path(id_map_dir) / "meta.json")
    if not id_meta.get("ok") and not allow_partial:
        raise ValueError("The ID map has exceptions: protocol B must move to KuaiRand (design doc 3.2), "
                         "or rerun with --allow-partial to split only the matched users")
    id_map = mo.read_id_map(id_map_dir)
    tables, inter, days, stats = build(id_map, cfg)
    with new_directory(output) as stage:
        inter.to_parquet(stage / "interactions.parquet", index=False)
        days.to_parquet(stage / "days.parquet", index=False)
        for split, frame in tables.items():
            frame.to_parquet(stage / f"queries_{split}.parquet", index=False)
        names = ["interactions.parquet", "days.parquet"] + [f"queries_{s}.parquet" for s in tables]
        meta = {**contracts.provenance(), **sidecar(cfg), "protocol": "B", "split": "all", "fold": None,
                "seed": cfg["temporal"]["seed"], "n_items": int(inter["item_id"].nunique()),
                "history_len": cfg["temporal"]["history_len"],
                "id_map_ok": bool(id_meta.get("ok")), "id_map_sha256": id_meta["files"]["id_map.parquet"],
                **stats, "files": {name: sha256(stage / name) for name in names}}
        save_json(stage / "meta.json", meta)
    return meta


def read_temporal_queries(directory: Path, split: str) -> pd.DataFrame:
    directory = Path(directory)
    meta = load_json(directory / "meta.json")
    frame = pd.read_parquet(directory / f"queries_{split}.parquet")
    frame["history"] = frame["history"].map(lambda values: [int(v) for v in values])
    validate_temporal_queries(frame, split, meta["cut_val_ms"], meta["cut_test_ms"], meta["history_len"])
    return frame
