"""Protocol C: KuaiRand-Pure for multi-objective ranking (design doc 3.3, 10.2).

Inputs: the three logs, user features and video features of KuaiRand-Pure. Every impression of the
three logs becomes one row of ``queries.parquet`` and the row-aligned ``labels.parquet``:

- split: logs listed in ``train_logs`` (default: both standard logs) -> train; the random-exposure
  log -> val before ``test_first_date`` and test from it on; a standard log left out of
  ``train_logs`` -> unused (still part of the users' click histories);
- ``query_id = user__seq`` with ``seq`` the impression's position in the user's merged,
  time-ordered log (ties: log order, then file row);
- history: the user's clicked videos strictly before the impression time, oldest first. It is
  stored as a pointer: ``prefix_end`` = number of such clicks in ``click_sequences.parquet``;
  ``histories(...)`` slices the last ``history_len`` of them;
- labels: click, long_view, like, follow, comment, forward, hate, play_time_ms, duration_ms,
  is_rand, plus watch_ratio and the D2Q-style duration bucket / within-bucket watch-time
  percentile, both fitted on train rows only.

``period`` marks standard rows that fall inside the random log's dates ("eval_window"): the
default training set includes them as the brief asks; drop them for a strictly-earlier training set.
Fully identical duplicate log rows (21,997 in the official files) are dropped when configured.
"""
from __future__ import annotations

from pathlib import Path

import numpy as np
import pandas as pd

from mmrr.artifacts import load_json, new_directory, save_json, sha256
from mmrr.models.two_tower import FIRST_ITEM
from mmrr.v3 import contracts
from mmrr.v3.config import sidecar
from mmrr.v3.data.queries import fold_assignment

LOGS = {
    "standard_4_08_to_4_21": "log_standard_4_08_to_4_21_pure.csv",
    "standard_4_22_to_5_08": "log_standard_4_22_to_5_08_pure.csv",
    "random_4_22_to_5_08": "log_random_4_22_to_5_08_pure.csv",
}
RANDOM_LOG = "random_4_22_to_5_08"
FEATURE_FILES = {"users": "user_features_pure.csv", "videos_basic": "video_features_basic_pure.csv",
                 "videos_statistic": "video_features_statistic_pure.csv"}
LOG_COLUMNS = ("user_id", "video_id", "date", "hourmin", "time_ms", "is_click", "is_like", "is_follow", "is_comment",
               "is_forward", "is_hate", "long_view", "play_time_ms", "duration_ms", "profile_stay_time",
               "comment_stay_time", "is_profile_enter", "is_rand", "tab")
QUERY_COLUMNS = ("query_id", "user", "split", "fold", "prefix_end", "history_len", "target", "time_ms", "date",
                 "hourmin", "tab", "log", "period")
LABEL_COLUMNS = ("query_id", "item_id", "click", "long_view", "like", "follow", "comment", "forward", "hate",
                 "play_time_ms", "duration_ms", "is_rand", "watch_ratio", "duration_bucket", "watch_pct")
TASKS = ("click", "long_view", "like", "follow", "comment", "forward", "hate")
SPLITS = ("train", "val", "test", "unused")


def read_logs(root: Path) -> pd.DataFrame:
    frames = []
    for order, (name, filename) in enumerate(LOGS.items()):
        frame = pd.read_csv(Path(root) / "data" / filename)
        if tuple(frame.columns) != LOG_COLUMNS:
            raise ValueError(f"{filename}: unexpected columns {list(frame.columns)}")
        frame["log"] = name
        frame["log_order"] = np.int8(order)
        frame["row_in_file"] = np.arange(len(frame), dtype=np.int64)
        frames.append(frame)
    return pd.concat(frames, ignore_index=True)


def duration_edges(durations, buckets: int) -> np.ndarray:
    values = np.asarray(durations, dtype=np.float64)
    values = values[values > 0]
    return np.unique(np.quantile(values, np.linspace(0, 1, buckets + 1)))


def bucketize(durations, edges: np.ndarray) -> np.ndarray:
    values = np.asarray(durations, dtype=np.float64)
    buckets = np.searchsorted(edges[1:-1], values, side="right").astype(np.int16)
    buckets[values <= 0] = -1
    return buckets


def watch_percentile(play_ms, buckets, train_mask) -> np.ndarray:
    """Percentile of play time within the duration bucket, against train rows only (D2Q)."""
    play = np.asarray(play_ms, dtype=np.float64)
    out = np.full(len(play), np.nan)
    for bucket in np.unique(buckets):
        if bucket < 0:
            continue
        rows = buckets == bucket
        reference = np.sort(play[rows & train_mask])
        if len(reference):
            out[rows] = np.searchsorted(reference, play[rows], side="right") / len(reference)
    return out


def click_prefix(users, times, click_users, click_times) -> np.ndarray:
    """Number of the user's clicks strictly before each time (both inputs any order)."""
    scale = np.int64(10) ** 13  # time_ms < 1e13
    click_keys = np.sort(np.asarray(click_users, dtype=np.int64) * scale + np.asarray(click_times, dtype=np.int64))
    keys = np.asarray(users, dtype=np.int64) * scale + np.asarray(times, dtype=np.int64)
    starts = np.searchsorted(click_keys, np.asarray(users, dtype=np.int64) * scale, side="left")
    return (np.searchsorted(click_keys, keys, side="left") - starts).astype(np.int32)


def build(data_root: Path, cfg: dict) -> dict:
    k = cfg["kuairand"]
    root = Path(data_root) / cfg["kuairand_dir"]
    unknown = sorted(set(k["train_logs"]) - set(LOGS))
    if unknown:
        raise ValueError(f"unknown train_logs {unknown}; choose from {list(LOGS)}")
    raw = read_logs(root)
    videos_basic = pd.read_csv(root / "data" / FEATURE_FILES["videos_basic"])
    videos_stat = pd.read_csv(root / "data" / FEATURE_FILES["videos_statistic"])
    users = pd.read_csv(root / "data" / FEATURE_FILES["users"])

    standard = raw["log"] != RANDOM_LOG
    exp = k["expected"]
    counts = {
        "rows_per_log": {name: int((raw["log"] == name).sum()) for name in LOGS},
        "standard_rows": int(standard.sum()), "random_rows": int((~standard).sum()),
        "users_in_logs": int(raw["user_id"].nunique()), "users_in_features": int(users["user_id"].nunique()),
        "videos_in_logs": int(raw["video_id"].nunique()), "videos_in_features": int(videos_basic["video_id"].nunique()),
        "videos_in_random_log": int(raw.loc[~standard, "video_id"].nunique()),
        "videos_in_standard_logs": int(raw.loc[standard, "video_id"].nunique()),
        "dates": {name: [int(raw.loc[raw["log"] == name, "date"].min()), int(raw.loc[raw["log"] == name, "date"].max())]
                  for name in LOGS},
    }
    checks = {
        "users == expected": counts["users_in_logs"] == exp["users"] == counts["users_in_features"],
        "standard_rows == expected": counts["standard_rows"] == exp["standard_rows"],
        "random_rows == expected": counts["random_rows"] == exp["random_rows"],
        "videos: logs == features": counts["videos_in_logs"] == counts["videos_in_features"],
        "videos == README text (7,583)": counts["videos_in_logs"] == exp["videos_readme_text"],
        "videos == README table (7,551)": counts["videos_in_logs"] == exp["videos_readme_table"],
        "random log has is_rand == 1 only": bool((raw.loc[~standard, "is_rand"] == 1).all()),
        "standard logs have is_rand == 0 only": bool((raw.loc[standard, "is_rand"] == 0).all()),
    }

    duplicated = raw.duplicated(subset=list(LOG_COLUMNS) + ["log"], keep="first")
    n_duplicates = int(duplicated.sum())
    duplicates_per_log = {name: int((duplicated & (raw["log"] == name)).sum()) for name in LOGS}
    frame = raw[~duplicated] if k["drop_exact_duplicates"] else raw
    frame = frame.sort_values(["user_id", "time_ms", "log_order", "row_in_file"], kind="stable").reset_index(drop=True)
    seq = frame.groupby("user_id", sort=False).cumcount().to_numpy()
    user_str = frame["user_id"].astype(str)
    query_id = user_str + "__" + pd.Series(seq).astype(str)

    is_random = (frame["log"] == RANDOM_LOG).to_numpy()
    split = np.where(is_random, np.where(frame["date"].to_numpy() < k["test_first_date"], "val", "test"),
                     np.where(frame["log"].isin(k["train_logs"]).to_numpy(), "train", "unused"))
    random_first_date = int(raw.loc[~standard, "date"].min())
    period = np.where(frame["date"].to_numpy() < random_first_date, "pre_eval", "eval_window")
    train_mask = split == "train"

    clicks = frame["is_click"].to_numpy() == 1
    prefix_end = click_prefix(frame["user_id"], frame["time_ms"], frame.loc[clicks, "user_id"],
                              frame.loc[clicks, "time_ms"])
    fold = np.full(len(frame), -1, dtype=np.int64)
    if train_mask.any():
        assignment = fold_assignment(sorted(user_str[train_mask].unique()), k["folds"], k["seed"])
        fold[train_mask] = user_str[train_mask].map(assignment).to_numpy()

    queries = pd.DataFrame({
        "query_id": query_id.astype("string"), "user": user_str.astype("string"),
        "split": pd.array(split, dtype="string"), "fold": fold, "prefix_end": prefix_end,
        "history_len": np.minimum(prefix_end, k["history_len"]).astype(np.int32),
        "target": frame["video_id"].astype(np.int64), "time_ms": frame["time_ms"].astype(np.int64),
        "date": frame["date"].astype(np.int32), "hourmin": frame["hourmin"].astype(np.int32),
        "tab": frame["tab"].astype(np.int16), "log": frame["log"].astype("string"),
        "period": pd.array(period, dtype="string"),
    })

    duration = frame["duration_ms"].to_numpy(dtype=np.float64)
    play = frame["play_time_ms"].to_numpy(dtype=np.float64)
    edges = duration_edges(duration[train_mask], k["duration_buckets"])
    buckets = bucketize(duration, edges)
    with np.errstate(divide="ignore", invalid="ignore"):
        ratio = np.where(duration > 0, play / duration, np.nan)
    labels = pd.DataFrame({
        "query_id": queries["query_id"], "item_id": frame["video_id"].astype(np.int64),
        "click": frame["is_click"].astype(np.int8), "long_view": frame["long_view"].astype(np.int8),
        "like": frame["is_like"].astype(np.int8), "follow": frame["is_follow"].astype(np.int8),
        "comment": frame["is_comment"].astype(np.int8), "forward": frame["is_forward"].astype(np.int8),
        "hate": frame["is_hate"].astype(np.int8), "play_time_ms": frame["play_time_ms"].astype(np.int64),
        "duration_ms": frame["duration_ms"].astype(np.int64), "is_rand": frame["is_rand"].astype(np.int8),
        "watch_ratio": ratio.astype(np.float32), "duration_bucket": buckets,
        "watch_pct": watch_percentile(play, buckets, train_mask).astype(np.float32),
    })

    click_frame = frame.loc[clicks, ["user_id", "video_id", "time_ms"]]  # already sorted by (user, time)
    click_users, starts = np.unique(click_frame["user_id"].to_numpy(), return_index=True)
    click_sequences = pd.DataFrame({
        "user": click_users.astype(str),
        "items": np.split(click_frame["video_id"].to_numpy(dtype=np.int64), starts[1:]),
        "times": np.split(click_frame["time_ms"].to_numpy(dtype=np.int64), starts[1:]),
    })

    catalog = np.sort(videos_basic["video_id"].to_numpy(dtype=np.int64))
    items = videos_basic.rename(columns={"video_id": "item_id"}).sort_values("item_id").reset_index(drop=True)
    items.insert(1, "row", np.arange(FIRST_ITEM, FIRST_ITEM + len(items), dtype=np.int32))
    train_clicks = labels.loc[train_mask & clicks, "item_id"].value_counts()
    train_shows = labels.loc[train_mask, "item_id"].value_counts()
    items["train_freq"] = items["item_id"].map(train_clicks).fillna(0).astype(np.int32)
    items["train_impressions"] = items["item_id"].map(train_shows).fillna(0).astype(np.int32)

    split_stats = {}
    for name in SPLITS:
        rows = split == name
        if not rows.any():
            continue
        split_stats[name] = {"rows": int(rows.sum()), "users": int(queries.loc[rows, "user"].nunique()),
                             "videos": int(labels.loc[rows, "item_id"].nunique()),
                             "dates": [int(queries.loc[rows, "date"].min()), int(queries.loc[rows, "date"].max())],
                             "positive_rate": {t: float(labels.loc[rows, t].mean()) for t in TASKS},
                             "rows_without_history": int((prefix_end[rows] == 0).sum()),
                             "mean_history_len": float(queries.loc[rows, "history_len"].mean())}
    duration_known = duration > 0
    long_view_rule = (play >= np.minimum(duration, 18_000)) & duration_known
    report = {
        "counts": counts, "checks": checks,
        "readme_note": (f"The files hold {counts['videos_in_logs']} videos (logs and video features) and that count "
                        f"is used. The README table's 7,551 equals the videos of the standard logs "
                        f"({counts['videos_in_standard_logs']}); the random log adds the rest."),
        "exact_duplicates": {"rows": n_duplicates, "per_log": duplicates_per_log,
                             "dropped": bool(k["drop_exact_duplicates"])},
        "rows_after_dedup": int(len(frame)),
        "same_user_time_ties": int(frame.duplicated(["user_id", "time_ms"]).sum()),
        "splits": split_stats,
        "duration_edges_ms": [float(e) for e in edges],
        "duration_unknown_rows": int((~duration_known).sum()),
        "long_view_matches_play>=min(duration,18s)": float((labels["long_view"].to_numpy() == long_view_rule)[duration_known].mean()),
        "click_events": int(clicks.sum()),
        "users_with_clicks": int(len(click_sequences)),
        "leak_risk_files": ["videos_statistic.parquet"],
    }
    return {"queries": queries, "labels": labels, "click_sequences": click_sequences, "items": items,
            "videos_statistic": videos_stat, "users": users, "report": report, "catalog": catalog}


def validate(queries: pd.DataFrame, labels: pd.DataFrame, test_first_date: int) -> None:
    missing = [c for c in QUERY_COLUMNS if c not in queries.columns] + \
              [c for c in LABEL_COLUMNS if c not in labels.columns]
    if missing:
        raise contracts.ContractError(f"kuairand: missing columns {missing}")
    if len(queries) != len(labels) or not (queries["query_id"].to_numpy() == labels["query_id"].to_numpy()).all():
        raise contracts.ContractError("kuairand: queries and labels must be row-aligned by query_id")
    if not queries["query_id"].is_unique:
        raise contracts.ContractError("kuairand: duplicate query_id")
    if not (queries["target"].to_numpy() == labels["item_id"].to_numpy()).all():
        raise contracts.ContractError("kuairand: target and item_id differ")
    if not set(queries["split"].unique()) <= set(SPLITS):
        raise contracts.ContractError("kuairand: unknown split")
    split, date, rand = queries["split"], queries["date"], labels["is_rand"]
    if (date[split == "val"] >= test_first_date).any() or (date[split == "test"] < test_first_date).any():
        raise contracts.ContractError("kuairand: val/test dates cross test_first_date")
    if (rand[split.isin(["val", "test"])] != 1).any() or (rand[split == "train"] != 0).any():
        raise contracts.ContractError("kuairand: val/test must be random exposure, train standard")
    if ((split == "train") != queries["fold"].between(0, 4)).any():
        raise contracts.ContractError("kuairand: train rows need fold 0..4, others -1")


def export(data_root: Path, output: Path, cfg: dict) -> dict:
    built = build(data_root, cfg)
    validate(built["queries"], built["labels"], cfg["kuairand"]["test_first_date"])
    root = Path(data_root) / cfg["kuairand_dir"] / "data"
    names = ("queries", "labels", "click_sequences", "items", "videos_statistic", "users")
    with new_directory(output) as stage:
        for name in names:
            built[name].to_parquet(stage / f"{name}.parquet", index=False)
        np.save(stage / "item_ids.npy", built["catalog"])
        save_json(stage / "report.json", built["report"])
        files = [f"{n}.parquet" for n in names] + ["item_ids.npy", "report.json"]
        meta = {**contracts.provenance(), **sidecar(cfg), "protocol": "C", "split": "all", "fold": None,
                "seed": cfg["kuairand"]["seed"], "n_items": int(len(built["catalog"])),
                "history_len": cfg["kuairand"]["history_len"], "test_first_date": cfg["kuairand"]["test_first_date"],
                "train_logs": cfg["kuairand"]["train_logs"], "tasks": list(TASKS),
                "query_columns": list(QUERY_COLUMNS), "label_columns": list(LABEL_COLUMNS),
                "history_rule": "clicked videos strictly before time_ms; last history_len of "
                                "click_sequences[user].items[:prefix_end]",
                "checks_passed": all(built["report"]["checks"][c] for c in built["report"]["checks"]
                                     if "README" not in c),
                "input_sha256": {p.name: sha256(p) for p in sorted(root.glob("*.csv"))},
                "files": {name: sha256(stage / name) for name in files}}
        save_json(stage / "meta.json", meta)
    return meta


def load_click_sequences(directory: Path) -> dict[str, tuple[np.ndarray, np.ndarray]]:
    frame = pd.read_parquet(Path(directory) / "click_sequences.parquet")
    return {str(u): (np.asarray(i, dtype=np.int64), np.asarray(t, dtype=np.int64))
            for u, i, t in zip(frame["user"], frame["items"], frame["times"])}


def histories(sequences: dict[str, tuple[np.ndarray, np.ndarray]], users, prefix_ends, limit: int) -> list[list[int]]:
    """Materialise histories (oldest first) for rows of ``queries.parquet``."""
    empty = (np.zeros(0, dtype=np.int64), np.zeros(0, dtype=np.int64))
    out = []
    for user, end in zip(users, prefix_ends):
        items = sequences.get(str(user), empty)[0]
        end = int(end)
        out.append(items[max(0, end - limit):end].tolist())
    return out


def read(directory: Path) -> tuple[pd.DataFrame, pd.DataFrame, dict]:
    directory = Path(directory)
    meta = load_json(directory / "meta.json")
    queries = pd.read_parquet(directory / "queries.parquet")
    labels = pd.read_parquet(directory / "labels.parquet")
    validate(queries, labels, meta["test_first_date"])
    return queries, labels, meta
