"""MicroLens item table (design doc 4.2 ``items/item_table.parquet``).

One row per catalog video (the 19,220 IDs of the HaNoRec titles file, equal to the official 50K
catalog). Columns:

- contract: item_id, row, title, hashtags, train_freq, has_cover, has_frames, likes, views;
- added: category (100K ``tags_to_summary``), cover_path, first_seen_ms, last_seen_ms,
  n_interactions, n_comments_100k.

``row`` follows the CLIP cache order (row = 2 + index; 0 = PAD, 1 = UNKNOWN), the same rows V2 used.
``train_freq`` counts protocol A training interactions only. Columns listed in ``LEAK_RISK`` are
global snapshots that include validation/test users (or later time): ablations only, never the
main line (design doc 3.4). ``comments_100k.parquet`` carries each 100K comment with the
interaction timestamp where the (user, item) pair is a 50K interaction, so protocol B can keep only
comments made before its cut-off.
"""
from __future__ import annotations

import re
from collections import Counter
from pathlib import Path

import numpy as np
import pandas as pd

from mmrr.artifacts import new_directory, save_json, sha256
from mmrr.models.two_tower import FIRST_ITEM
from mmrr.v3 import contracts, paths
from mmrr.v3.config import sidecar
from mmrr.v3.data import microlens_official as mo

CONTRACT_COLUMNS = ("item_id", "row", "title", "hashtags", "train_freq", "has_cover", "has_frames", "likes",
                    "views")
EXTRA_COLUMNS = ("category", "cover_path", "first_seen_ms", "last_seen_ms", "n_interactions", "n_comments_100k")
LEAK_RISK = ("likes", "views", "first_seen_ms", "last_seen_ms", "n_interactions", "n_comments_100k")

_TAG_END = re.compile(r"[!?,;:，。！？；：()\[\]【】]|\.(?:\s|$)")
MAX_TAG_WORDS = 6


def parse_hashtags(title: str) -> list[str]:
    """Hashtags of a translated title: text after each '#' up to the next '#' or punctuation.

    The English titles are machine translations of Chinese ``#tag`` lists, so a tag's end is not
    marked; segments are cut at punctuation and capped at six words, lower-cased, de-duplicated.
    """
    tags: list[str] = []
    for segment in (title or "").split("#")[1:]:
        words = _TAG_END.split(segment, maxsplit=1)[0].split()
        if not words:
            continue
        tag = " ".join(words[:MAX_TAG_WORDS]).lower()
        if tag not in tags:
            tags.append(tag)
    return tags


def _catalog_rows(titles: dict[int, str], clip_dir: Path | None) -> tuple[np.ndarray, np.ndarray | None, str]:
    ids = np.asarray(sorted(titles), dtype=np.int64)
    if clip_dir is not None and (clip_dir / "item_ids.npy").is_file():
        clip_ids = np.load(clip_dir / "item_ids.npy").astype(np.int64)
        if not np.array_equal(np.sort(clip_ids), ids):
            raise ValueError(f"{clip_dir}/item_ids.npy and the titles catalog differ")
        has_img = np.load(clip_dir / "item_has_img.npy") if (clip_dir / "item_has_img.npy").is_file() else None
        return clip_ids, has_img, "clip_cache"
    return ids, None, "sorted_titles"


def build(data_root: Path, cfg: dict, clip_dir: Path | None = None) -> tuple[pd.DataFrame, pd.DataFrame, dict]:
    root = Path(data_root)
    subset, official, o100 = root / cfg["subset_dir"], root / cfg["official_50k_dir"], root / cfg["official_100k_dir"]
    titles = mo.read_titles(subset / mo.SUBSET_FILES["titles"])
    official_titles = mo.read_titles(official / mo.OFFICIAL_FILES["titles"])
    order, has_img, row_source = _catalog_rows(titles, clip_dir)
    frame = pd.DataFrame({"item_id": order, "row": np.arange(FIRST_ITEM, FIRST_ITEM + len(order), dtype=np.int32)})
    frame["title"] = pd.array([titles[int(i)] for i in order], dtype="string")
    frame["hashtags"] = [parse_hashtags(titles[int(i)]) for i in order]

    train = mo.read_sequences(subset / mo.SUBSET_FILES["train"])
    counts = Counter(i for items in train.values() for i in items)
    frame["train_freq"] = np.asarray([counts.get(int(i), 0) for i in order], dtype=np.int32)

    images = subset / "images"
    if images.is_dir():
        files = {int(p.stem): p for p in images.iterdir() if p.suffix.lower() in {".jpg", ".jpeg", ".png"}
                 and p.stem.isdigit()}
        frame["has_cover"] = [int(i) in files for i in order]
        frame["cover_path"] = pd.array([files[int(i)].relative_to(root).as_posix() if int(i) in files else None
                                        for i in order], dtype="string")
        cover_source = "images_dir"
    else:
        present = has_img.astype(bool) if has_img is not None else np.zeros(len(order), dtype=bool)
        frame["has_cover"] = present
        frame["cover_path"] = pd.array([f"{cfg['subset_dir']}/images/{int(i)}.jpg" if ok else None
                                        for i, ok in zip(order, present)], dtype="string")
        cover_source = "clip_cache.item_has_img (paths not checked: images/ not on this machine)"
    frame["has_frames"] = False  # official 50K frames are not downloaded yet; WS3 sets this when they are.

    likes = mo.read_likes_views(official / mo.OFFICIAL_FILES["likes_views"])
    frame = frame.merge(likes, on="item_id", how="left", validate="one_to_one")
    frame["likes"] = frame["likes"].astype("Int64")
    frame["views"] = frame["views"].astype("Int64")

    tags = mo.read_tags(o100 / mo.OFFICIAL_100K_FILES["tags"]) if (o100 / mo.OFFICIAL_100K_FILES["tags"]).is_file() \
        else pd.DataFrame({"item_id": pd.Series(dtype="int64"), "tag": pd.Series(dtype="string")})
    frame = frame.merge(tags.rename(columns={"tag": "category"}), on="item_id", how="left", validate="one_to_one")

    pairs = mo.read_pairs_csv(official / mo.OFFICIAL_FILES["pairs_csv"])
    seen = pairs.groupby("item")["timestamp"].agg(["min", "max", "size"]).rename(
        columns={"min": "first_seen_ms", "max": "last_seen_ms", "size": "n_interactions"})
    frame = frame.merge(seen, left_on="item_id", right_index=True, how="left")
    frame["first_seen_ms"] = frame["first_seen_ms"].astype("Int64")
    frame["last_seen_ms"] = frame["last_seen_ms"].astype("Int64")
    frame["n_interactions"] = frame["n_interactions"].fillna(0).astype(np.int32)

    comments_path = o100 / mo.OFFICIAL_100K_FILES["comments"]
    comment_stats: dict = {}
    if comments_path.is_file():
        comments, comment_stats = mo.read_comments(comments_path)
        stamped = comments.merge(pairs.rename(columns={"item": "item_id"}), on=["user", "item_id"], how="left",
                                 validate="many_to_one")
        stamped["timestamp"] = stamped["timestamp"].astype("Int64")
        stamped["in_50k"] = stamped["timestamp"].notna()
        per_item = comments.groupby("item_id").size()
        frame["n_comments_100k"] = frame["item_id"].map(per_item).fillna(0).astype(np.int32)
        pair_keys = pd.MultiIndex.from_frame(pairs[["user", "item"]])
        comment_keys = pd.MultiIndex.from_frame(comments[["user", "item_id"]])
        comment_stats.update({
            "users": int(comments["user"].nunique()), "items": int(comments["item_id"].nunique()),
            "max_item_id": int(comments["item_id"].max()),
            "comments_matching_50k_interaction": int(stamped["in_50k"].sum()),
            "interactions_50k_with_comment": int(pair_keys.isin(comment_keys).sum()),
            "interactions_50k": int(len(pairs)),
        })
    else:
        stamped = pd.DataFrame(columns=["user", "item_id", "comment", "timestamp", "in_50k"])
        frame["n_comments_100k"] = np.zeros(len(frame), dtype=np.int32)

    frame = frame[list(CONTRACT_COLUMNS + EXTRA_COLUMNS)]
    validate_item_table(frame)
    hashtag_counts = frame["hashtags"].map(len)
    stats = {
        "n_items": int(len(frame)), "row_source": row_source, "cover_source": cover_source,
        "titles_identical_to_official": int(sum(official_titles.get(int(i)) == titles[int(i)] for i in order)),
        "items_with_hashtags": int((hashtag_counts > 0).sum()),
        "distinct_hashtags": int(len({t for tags_ in frame["hashtags"] for t in tags_})),
        "hashtags_per_item_mean": float(hashtag_counts.mean()),
        "items_with_category": int(frame["category"].notna().sum()),
        "distinct_categories": int(frame["category"].nunique()),
        "items_with_likes_views": int(frame["likes"].notna().sum()),
        "items_unseen_in_train": int((frame["train_freq"] == 0).sum()),
        "has_cover": int(frame["has_cover"].sum()),
        "comments_100k": comment_stats,
        "missing_rate": {c: float(frame[c].isna().mean()) for c in frame.columns if c != "hashtags"},
    }
    return frame, stamped, stats


def validate_item_table(frame: pd.DataFrame) -> None:
    missing = [c for c in CONTRACT_COLUMNS if c not in frame.columns]
    if missing:
        raise contracts.ContractError(f"item_table: missing columns {missing}")
    if not frame["item_id"].is_unique or not frame["row"].is_unique:
        raise contracts.ContractError("item_table: item_id and row must be unique")
    if frame["row"].min() < FIRST_ITEM:
        raise contracts.ContractError("item_table: rows 0 (PAD) and 1 (UNKNOWN) are reserved")
    if (frame["train_freq"] < 0).any():
        raise contracts.ContractError("item_table: negative train_freq")
    if not all(isinstance(t, (list, np.ndarray)) for t in frame["hashtags"]):
        raise contracts.ContractError("item_table: hashtags must be lists")


def export(data_root: Path, output: Path, cfg: dict, clip_dir: Path | None = None) -> dict:
    clip_dir = clip_dir if clip_dir is not None else paths.clip_cache_dir()
    frame, comments, stats = build(data_root, cfg, clip_dir)
    root = Path(data_root)
    inputs = {
        "titles": root / cfg["subset_dir"] / mo.SUBSET_FILES["titles"],
        "train": root / cfg["subset_dir"] / mo.SUBSET_FILES["train"],
        "pairs_csv": root / cfg["official_50k_dir"] / mo.OFFICIAL_FILES["pairs_csv"],
        "likes_views": root / cfg["official_50k_dir"] / mo.OFFICIAL_FILES["likes_views"],
        "tags": root / cfg["official_100k_dir"] / mo.OFFICIAL_100K_FILES["tags"],
        "comments": root / cfg["official_100k_dir"] / mo.OFFICIAL_100K_FILES["comments"],
        "clip_item_ids": Path(clip_dir) / "item_ids.npy",
    }
    with new_directory(output) as stage:
        frame.to_parquet(stage / "item_table.parquet", index=False)
        np.save(stage / "item_ids.npy", frame.sort_values("row")["item_id"].to_numpy(dtype=np.int64))
        comments.to_parquet(stage / "comments_100k.parquet", index=False)
        meta = {**contracts.provenance(), **sidecar(cfg), "split": "all", "fold": None, "seed": None,
                "n_items": int(len(frame)), "columns": list(frame.columns),
                "contract_columns": list(CONTRACT_COLUMNS), "leak_risk_columns": list(LEAK_RISK),
                "row_rule": "row = 2 + index in item_ids.npy (0 = PAD, 1 = UNKNOWN)",
                "hashtag_rule": "text after '#', cut at punctuation, at most 6 words, lower-case, unique",
                "train_freq_rule": "count of the item in protocol A train.tsv sequences",
                "stats": stats,
                "input_sha256": {k: sha256(v) for k, v in inputs.items() if v.is_file()},
                "files": {name: sha256(stage / name)
                          for name in ("item_table.parquet", "item_ids.npy", "comments_100k.parquet")}}
        save_json(stage / "meta.json", meta)
    return meta


def read_item_table(directory: Path) -> pd.DataFrame:
    frame = pd.read_parquet(Path(directory) / "item_table.parquet")
    frame["hashtags"] = frame["hashtags"].map(lambda values: [str(v) for v in values])
    validate_item_table(frame)
    return frame
