"""Official MicroLens files and the HaNoRec-subset ID check (design doc 3.2).

The HaNoRec release (``$MMRR_DATA_ROOT/microlens/``) is the protocol A data. The official
MicroLens-50K release adds timestamps. ``verify`` proves, user by user and position by position,
that both describe the same interactions, and attaches the official timestamp to every
(user, position) of the HaNoRec splits:

1. items: identical title text means identical video; otherwise fall back to a unique
   normalised-title match in the official catalog;
2. users: identical item sequence under the same user ID; otherwise fall back to a unique
   sequence-hash match among official users;
3. timestamps: (official user, item) is unique in ``MicroLens-50k_pairs.csv``; its timestamp must
   be non-decreasing along the HaNoRec sequence and the per-user order of the CSV must equal
   ``MicroLens-50k_pairs.tsv``.

Anything that does not match is listed one by one in the report; nothing is silently dropped.
"""
from __future__ import annotations

import csv
import hashlib
import re
from collections import Counter
from pathlib import Path

import numpy as np
import pandas as pd

from mmrr.artifacts import new_directory, save_json, sha256
from mmrr.v3 import contracts
from mmrr.v3.config import sidecar

SUBSET_FILES = {"pairs": "Microlens_pairs.csv", "titles": "Microlens_titles.csv",
                "train": "train.tsv", "val": "val.tsv", "test": "test.tsv"}
OFFICIAL_FILES = {"pairs_csv": "MicroLens-50k_pairs.csv", "pairs_tsv": "MicroLens-50k_pairs.tsv",
                  "titles": "MicroLens-50k_titles.csv", "likes_views": "MicroLens-50k_likes_and_views.txt"}
OFFICIAL_100K_FILES = {"tags": "tags_to_summary.csv", "comments": "MicroLens-100k_comment_en.txt"}

ID_MAP_COLUMNS = ("hanorec_user", "official_user", "position", "item_id", "official_item_id", "timestamp",
                  "split", "day")
DAY_MS = 86_400_000


# ---------------------------------------------------------------- readers

def read_sequences(path: Path) -> dict[str, list[int]]:
    """``user<TAB>item item ...`` rows (LF or CRLF, optional BOM), file order kept."""
    result: dict[str, list[int]] = {}
    with Path(path).open(encoding="utf-8-sig", newline="") as stream:
        for line_no, line in enumerate(stream, 1):
            line = line.rstrip("\r\n")
            if not line.strip():
                continue
            user, sep, items = line.partition("\t")
            user = user.strip()
            if not sep or not user:
                raise ValueError(f"{path}:{line_no}: expected 'user<TAB>items'")
            if user in result:
                raise ValueError(f"{path}:{line_no}: duplicate user {user}")
            result[user] = [int(v) for v in items.split()]
    return result


def read_pairs_csv(path: Path) -> pd.DataFrame:
    frame = pd.read_csv(path, dtype={"user": "int64", "item": "int64", "timestamp": "int64"})
    if list(frame.columns) != ["user", "item", "timestamp"]:
        raise ValueError(f"{path}: expected columns user,item,timestamp, got {list(frame.columns)}")
    return frame


def read_titles(path: Path) -> dict[int, str]:
    result: dict[int, str] = {}
    with Path(path).open(encoding="utf-8-sig", newline="") as stream:
        reader = csv.DictReader(stream)
        if reader.fieldnames is None or not {"item", "title"} <= set(reader.fieldnames):
            raise ValueError(f"{path}: expected columns item,title")
        for row in reader:
            item = int(row["item"])
            if item in result:
                raise ValueError(f"{path}: duplicate item {item}")
            result[item] = row["title"] or ""
    return result


def read_likes_views(path: Path) -> pd.DataFrame:
    frame = pd.read_csv(path, sep="\t", header=None, names=["item_id", "likes", "views"],
                        dtype={"item_id": "int64", "likes": "int64", "views": "int64"})
    if not frame["item_id"].is_unique:
        raise ValueError(f"{path}: duplicate item ids")
    return frame


def read_tags(path: Path) -> pd.DataFrame:
    """100K ``tags_to_summary.csv``: ``item,tag`` without a header (one summary tag per video)."""
    frame = pd.read_csv(path, header=None, names=["item_id", "tag"], dtype={"item_id": "int64", "tag": "string"})
    if not frame["item_id"].is_unique:
        raise ValueError(f"{path}: duplicate item ids")
    return frame


_COMMENT_HEAD = re.compile(r"^(\d+)\t(\d+)(?:\t(.*)|(.*))$", re.S)


def read_comments(path: Path) -> tuple[pd.DataFrame, dict]:
    """100K comments ``user<TAB>item<TAB>text``.

    41 rows of the official file lost the second TAB (``user<TAB>itemText``): the leading digits are
    taken as the item. A line that does not start with ``user<TAB>item`` continues the previous
    comment (an embedded newline). Both repairs are counted in the returned stats.
    """
    users, items, texts = [], [], []
    stats = {"rows": 0, "missing_second_tab": 0, "continuation_lines": 0}
    with Path(path).open(encoding="utf-8", newline="") as stream:
        for raw in stream:
            line = raw.rstrip("\r\n")
            match = _COMMENT_HEAD.match(line)
            if match is None:
                if not texts:
                    raise ValueError(f"{path}: first line is not 'user<TAB>item<TAB>text'")
                texts[-1] = f"{texts[-1]}\n{line}"
                stats["continuation_lines"] += 1
                continue
            user, item, text, glued = match.groups()
            if text is None:
                stats["missing_second_tab"] += 1
                text = glued.strip()
            users.append(int(user))
            items.append(int(item))
            texts.append(text)
    stats["rows"] = len(users)
    frame = pd.DataFrame({"user": np.asarray(users, dtype=np.int64), "item_id": np.asarray(items, dtype=np.int64),
                          "comment": pd.array(texts, dtype="string")})
    return frame, stats


def local_day(timestamps_ms, tz_offset_hours: int) -> np.ndarray:
    """Calendar day (YYYYMMDD int) of millisecond timestamps in the platform's time zone."""
    values = np.asarray(timestamps_ms, dtype="int64") + int(tz_offset_hours) * 3_600_000
    days = pd.to_datetime(values, unit="ms")
    return (days.year * 10000 + days.month * 100 + days.day).to_numpy(dtype=np.int32)


# ---------------------------------------------------------------- mapping

def normalise_title(text: str) -> str:
    return re.sub(r"\s+", " ", (text or "").strip().lower())


def sequence_hash(items) -> str:
    return hashlib.sha1(" ".join(str(int(i)) for i in items).encode("ascii")).hexdigest()


def map_items(subset_titles: dict[int, str], official_titles: dict[int, str]) -> tuple[dict[int, int], Counter, list]:
    by_title: dict[str, list[int]] = {}
    for item, title in official_titles.items():
        by_title.setdefault(normalise_title(title), []).append(item)
    mapping, methods, exceptions = {}, Counter(), []
    for item, title in subset_titles.items():
        if item in official_titles and official_titles[item] == title:
            mapping[item] = item
            methods["identity"] += 1
            continue
        candidates = by_title.get(normalise_title(title), [])
        if len(candidates) == 1:
            mapping[item] = candidates[0]
            methods["title"] += 1
        else:
            methods["unmapped"] += 1
            exceptions.append({"kind": "item_unmapped", "item_id": item, "title": title,
                               "official_candidates": candidates[:5]})
    return mapping, methods, exceptions


def map_users(subset: dict[str, list[int]], official: dict[str, list[int]],
              item_map: dict[int, int]) -> tuple[dict[str, str], Counter, list]:
    by_hash: dict[str, list[str]] = {}
    for user, items in official.items():
        by_hash.setdefault(sequence_hash(items), []).append(user)
    mapping, methods, exceptions = {}, Counter(), []
    for user, items in subset.items():
        translated = [item_map.get(i) for i in items]
        if any(i is None for i in translated):
            methods["unmapped"] += 1
            exceptions.append({"kind": "user_has_unmapped_items", "hanorec_user": user,
                               "items": [i for i, t in zip(items, translated) if t is None][:10]})
            continue
        if official.get(user) == translated:
            mapping[user] = user
            methods["identity"] += 1
            continue
        candidates = by_hash.get(sequence_hash(translated), [])
        if len(candidates) == 1:
            mapping[user] = candidates[0]
            methods["sequence_hash"] += 1
        else:
            methods["unmapped"] += 1
            exceptions.append({"kind": "user_unmapped", "hanorec_user": user, "length": len(items),
                               "same_id_official_length": len(official.get(user, [])),
                               "hash_candidates": candidates[:5]})
    return mapping, methods, exceptions


# ---------------------------------------------------------------- verification

def _paths(data_root: Path, cfg: dict) -> dict[str, Path]:
    root = Path(data_root)
    found = {f"subset_{k}": root / cfg["subset_dir"] / v for k, v in SUBSET_FILES.items()}
    found.update({f"official_{k}": root / cfg["official_50k_dir"] / v for k, v in OFFICIAL_FILES.items()})
    missing = [str(p) for p in found.values() if not p.is_file()]
    if missing:
        raise FileNotFoundError(f"Missing MicroLens files: {missing}")
    return found


def verify(data_root: Path, cfg: dict) -> tuple[pd.DataFrame, dict]:
    files = _paths(data_root, cfg)
    subset_pairs = read_sequences(files["subset_pairs"])
    official_tsv = read_sequences(files["official_pairs_tsv"])
    pairs = read_pairs_csv(files["official_pairs_csv"])
    splits = {s: read_sequences(files[f"subset_{s}"]) for s in contracts.SPLITS}
    exceptions: list[dict] = []

    # HaNoRec splits are a partition of HaNoRec pairs with identical sequences.
    split_of: dict[str, str] = {}
    split_report = {}
    for split, rows in splits.items():
        same = 0
        for user, items in rows.items():
            if user in split_of:
                exceptions.append({"kind": "user_in_two_splits", "hanorec_user": user,
                                   "splits": [split_of[user], split]})
            split_of[user] = split
            if subset_pairs.get(user) == items:
                same += 1
            else:
                exceptions.append({"kind": "split_differs_from_subset_pairs", "hanorec_user": user, "split": split})
        split_report[split] = {"users": len(rows), "identical_to_subset_pairs": same,
                               "interactions": int(sum(map(len, rows.values())))}
    not_in_split = sorted(set(subset_pairs) - set(split_of), key=_user_key)
    for user in not_in_split:
        exceptions.append({"kind": "subset_pairs_user_not_in_any_split", "hanorec_user": user})

    # Item and user mapping (identity first, then title / sequence-hash fallbacks).
    item_map, item_methods, item_exc = map_items(read_titles(files["subset_titles"]),
                                                 read_titles(files["official_titles"]))
    sequences = {u: items for rows in splits.values() for u, items in rows.items()}
    user_map, user_methods, user_exc = map_users(sequences, official_tsv, item_map)
    exceptions += item_exc + user_exc

    # Official CSV: (user, item) unique; per-user timestamp order reproduces the official TSV.
    duplicates = int(pairs.duplicated(["user", "item"]).sum())
    if duplicates:
        exceptions.append({"kind": "official_csv_duplicate_user_item", "count": duplicates})
    ordered = pairs.sort_values(["user", "timestamp"], kind="stable")
    ties = int(ordered.duplicated(["user", "timestamp"]).sum())
    csv_sequences = ordered.groupby("user", sort=False)["item"].agg(list)
    csv_vs_tsv = sum(1 for user, items in csv_sequences.items() if official_tsv.get(str(user)) == items)
    for user, items in csv_sequences.items():
        if official_tsv.get(str(user)) != items:
            exceptions.append({"kind": "official_csv_order_differs_from_tsv", "official_user": int(user)})

    # Attach timestamps by (official user, official item): one merge over all mapped interactions.
    users, positions, items, split_names = [], [], [], []
    for split, rows in splits.items():
        for user, sequence in rows.items():
            if user in user_map:
                users += [user] * len(sequence)
                positions += range(len(sequence))
                items += sequence
                split_names += [split] * len(sequence)
    long = pd.DataFrame({
        "hanorec_user": pd.array(users, dtype="string"),
        "official_user": np.asarray([int(user_map[u]) for u in users], dtype=np.int64),
        "position": np.asarray(positions, dtype=np.int32),
        "item_id": np.asarray(items, dtype=np.int64),
        "official_item_id": np.asarray([item_map[i] for i in items], dtype=np.int64),
        "split": pd.array(split_names, dtype="string"),
    })
    stamped = long.merge(pairs.drop_duplicates(["user", "item"]).rename(
        columns={"user": "official_user", "item": "official_item_id"}),
        on=["official_user", "official_item_id"], how="left", sort=False, validate="many_to_one")
    missing_users = stamped.loc[stamped["timestamp"].isna(), "hanorec_user"].unique().tolist()
    for user in missing_users:
        exceptions.append({"kind": "timestamp_missing", "hanorec_user": str(user)})
    id_map = stamped[~stamped["hanorec_user"].isin(missing_users)].copy()
    id_map["timestamp"] = id_map["timestamp"].astype(np.int64)
    id_map = id_map[[c for c in ID_MAP_COLUMNS if c != "day"]].reset_index(drop=True)
    step_back = (id_map["hanorec_user"].eq(id_map["hanorec_user"].shift())
                 & (id_map["timestamp"] < id_map["timestamp"].shift()))
    backwards = id_map.loc[step_back, "hanorec_user"].unique().tolist()
    non_monotonic = len(backwards)
    for user in backwards:
        exceptions.append({"kind": "timestamps_not_chronological", "hanorec_user": str(user)})
    id_map["day"] = local_day(id_map["timestamp"], cfg["tz_offset_hours"])

    n_users = len(sequences)
    n_interactions = int(sum(map(len, sequences.values())))
    report = {
        "files_sha256": {name: sha256(path) for name, path in sorted(files.items())},
        "counts": {
            "subset_pairs_users": len(subset_pairs),
            "subset_pairs_interactions": int(sum(map(len, subset_pairs.values()))),
            "official_tsv_users": len(official_tsv),
            "official_tsv_interactions": int(sum(map(len, official_tsv.values()))),
            "official_csv_rows": int(len(pairs)),
            "official_csv_users": int(pairs["user"].nunique()),
            "official_csv_items": int(pairs["item"].nunique()),
            "official_max_item_id": int(pairs["item"].max()),
            "split_users": n_users,
            "split_interactions": n_interactions,
        },
        "subset_pairs_vs_official_tsv_identical_users": sum(1 for u, s in subset_pairs.items()
                                                            if official_tsv.get(u) == s),
        "splits": split_report,
        "item_mapping": dict(item_methods),
        "user_mapping": dict(user_methods),
        "official_csv": {"duplicate_user_item": duplicates, "same_user_timestamp_ties": ties,
                         "users_where_timestamp_order_equals_tsv": csv_vs_tsv},
        "timestamps": {"attached": int(len(id_map)), "users_not_chronological": non_monotonic,
                       "min_ms": int(id_map["timestamp"].min()) if len(id_map) else None,
                       "max_ms": int(id_map["timestamp"].max()) if len(id_map) else None,
                       "tz_offset_hours": cfg["tz_offset_hours"]},
        "match_rate_users": (id_map["hanorec_user"].nunique() / n_users) if n_users else 0.0,
        "match_rate_interactions": (len(id_map) / n_interactions) if n_interactions else 0.0,
        "n_exceptions": len(exceptions),
        "exceptions": exceptions,
    }
    report["ok"] = bool(report["match_rate_interactions"] == 1.0 and not exceptions)
    return id_map, report


def _user_key(user: str):
    return (0, int(user)) if user.isdigit() else (1, user)


def validate_id_map(frame: pd.DataFrame) -> None:
    missing = [c for c in ID_MAP_COLUMNS if c not in frame.columns]
    if missing:
        raise contracts.ContractError(f"id_map: missing columns {missing}")
    if frame.duplicated(["hanorec_user", "position"]).any():
        raise contracts.ContractError("id_map: duplicate (hanorec_user, position)")
    if frame.duplicated(["official_user", "official_item_id"]).any():
        raise contracts.ContractError("id_map: duplicate (official_user, official_item_id)")
    ordered = frame.sort_values(["hanorec_user", "position"], kind="stable")
    same_user = ordered["hanorec_user"].to_numpy()[1:] == ordered["hanorec_user"].to_numpy()[:-1]
    if (np.diff(ordered["timestamp"].to_numpy())[same_user] < 0).any():
        raise contracts.ContractError("id_map: timestamps decrease along a user's sequence")
    if not set(frame["split"].unique()) <= set(contracts.SPLITS):
        raise contracts.ContractError("id_map: unknown split")


def export(data_root: Path, output: Path, cfg: dict, allow_exceptions: bool = False) -> dict:
    id_map, report = verify(data_root, cfg)
    if not report["ok"] and not allow_exceptions:
        raise ValueError(f"ID check found {report['n_exceptions']} exceptions "
                         f"(interaction match rate {report['match_rate_interactions']:.6f}); "
                         "rerun with --allow-exceptions to write the partial map and report")
    validate_id_map(id_map)
    with new_directory(output) as stage:
        id_map.to_parquet(stage / "id_map.parquet", index=False)
        save_json(stage / "verify_report.json", report)
        if report["exceptions"]:
            pd.DataFrame(report["exceptions"]).to_csv(stage / "exceptions.csv", index=False)
        meta = {**contracts.provenance(), **sidecar(cfg), "split": "all", "fold": None, "seed": None,
                "n_items": int(id_map["item_id"].nunique()), "n_users": int(id_map["hanorec_user"].nunique()),
                "n_rows": int(len(id_map)), "ok": report["ok"],
                "match_rate_users": report["match_rate_users"],
                "match_rate_interactions": report["match_rate_interactions"],
                "n_exceptions": report["n_exceptions"],
                "input_sha256": report["files_sha256"],
                "columns": list(ID_MAP_COLUMNS),
                "files": {"id_map.parquet": sha256(stage / "id_map.parquet"),
                          "verify_report.json": sha256(stage / "verify_report.json")}}
        save_json(stage / "meta.json", meta)
    return meta


def read_id_map(directory: Path) -> pd.DataFrame:
    frame = pd.read_parquet(Path(directory) / "id_map.parquet")
    validate_id_map(frame)
    return frame
