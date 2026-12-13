"""v3-build-items: raw item features in contract form (design doc 4.2, 5.1, 5.4).

Writes under the items root (default ``$MMRR_OUTPUT_ROOT/v3/items/``)::

    item_table.parquet                    item_id, row, title, hashtags, train_freq(_fold{k}), ...
    hashtags/{vocab.json,bow.npz,meta.json}
    vectors/text_clip/  vectors/cover_clip/  vectors/fusion_clip/

``row`` is the model row: 0 = PAD, 1 = UNKNOWN, catalog items start at 2 in ``item_ids`` order.
``train_freq`` counts training-user interactions only; ``train_freq_fold{k}`` leaves fold k out.
``likes``/``views`` come from the global 50K snapshot and are for labelled ablations only.
"""
from __future__ import annotations

import csv
import json
from collections import Counter
from dataclasses import dataclass
from pathlib import Path

import numpy as np

from mmrr.artifacts import save_json, sha256
from mmrr.data.loaders import clean_title
from mmrr.v3 import contracts
from mmrr.v3.config import sidecar
from mmrr.v3.items import hashtags as ht
from mmrr.v3.items.behavior import TrainingBehavior, frequency, item_index

ROW_OFFSET = 2  # rows 0 and 1 are PAD and UNKNOWN in every model table
SCHEMA = {
    "dataset": str,
    "clip_cache": str,
    "hashtag_min_videos": int,
    "align_dim": int,
    "align_temperature": float,
    "align_logq": bool,
    "align_positive_pairs": [str],
    "align_window": int,
    "align_co_occurrence_span": int,
    "align_kind_weights": {"transition": float, "co_occurrence": float},
    "align_popularity": str,
    "align_inputs": [str],
    "align_tag_dim": int,
    "align_hidden": int,
    "align_dropout": float,
    "align_batch": int,
    "align_epochs": int,
    "align_lr": float,
    "align_weight_decay": float,
    "align_threads": int,
    "semantic_id_levels": int,
    "semantic_id_codebook": int,
    "semantic_id_n_init": int,
    "eval_ks": [int],
    "folds": int,
    "seed": int,
}


@dataclass
class ClipCache:
    item_ids: np.ndarray
    text: np.ndarray
    image: np.ndarray
    has_image: np.ndarray
    sha256: dict

    @classmethod
    def load(cls, directory: Path) -> "ClipCache":
        names = ("item_ids.npy", "item_text.npy", "item_img.npy", "item_has_img.npy")
        item_ids, text, image, has_image = (np.load(directory / n) for n in names)
        item_ids = item_ids.astype(np.int64)
        contracts.validate_item_ids(item_ids)
        if np.any(np.diff(item_ids) <= 0):
            raise ValueError(f"{directory}: item_ids must be ascending")
        if not (len(text) == len(image) == len(has_image) == len(item_ids)):
            raise ValueError(f"{directory}: arrays not aligned with item_ids")
        return cls(item_ids, text.astype(np.float32), image.astype(np.float32), has_image.astype(bool),
                   {n: sha256(directory / n) for n in names})

    def fusion(self) -> np.ndarray:
        """V2 content route: normalized equal-weight text + cover (cover zeroed when missing)."""
        mixed = 0.5 * self.text + 0.5 * self.image * self.has_image[:, None]
        return (mixed / np.maximum(np.linalg.norm(mixed, axis=1, keepdims=True), 1e-12)).astype(np.float32)


def read_titles_csv(path: Path) -> dict[int, str]:
    out = {}
    with path.open(encoding="utf-8-sig", newline="") as stream:
        for row in csv.DictReader(stream):
            out[int(row["item"])] = clean_title(row["title"])
    return out


def read_likes_views(path: Path) -> dict[int, tuple[int, int]]:
    out = {}
    if not path.is_file():
        return out
    for line in path.read_text(encoding="utf-8").splitlines():
        parts = line.split()
        if len(parts) == 3:
            out[int(parts[0])] = (int(parts[1]), int(parts[2]))
    return out


def read_categories(path: Path) -> dict[int, str]:
    """MicroLens-100K tags_to_summary.csv (item, category); 50K ids are the same videos (WS1 id_map)."""
    out = {}
    if not path.is_file():
        return out
    with path.open(encoding="utf-8-sig", newline="") as stream:
        for row in csv.reader(stream):
            if len(row) >= 2 and row[0].strip().isdigit():
                out[int(row[0])] = row[1].strip()
    return out


def clip_cache_dir(output_root: Path, cfg: dict) -> Path:
    return Path(output_root) / cfg["clip_cache"]


def build(data_root: Path, output_root: Path, items_root: Path, cfg: dict) -> dict:
    data_root, items_root = Path(data_root), Path(items_root)
    cache_dir = clip_cache_dir(output_root, cfg)
    cache = ClipCache.load(cache_dir)
    dataset_dir = data_root / cfg["dataset"]
    titles_path = next(iter(sorted(dataset_dir.glob("*_titles.csv"))))
    titles = read_titles_csv(titles_path)
    missing = [int(i) for i in cache.item_ids if int(i) not in titles]
    if missing:
        raise ValueError(f"{len(missing)} cached items have no title, e.g. {missing[:5]}")

    behavior = TrainingBehavior.load(data_root, cfg["dataset"], cfg["folds"], cfg["seed"])
    index = item_index(cache.item_ids)
    parsed = [ht.parse_title(titles[int(i)]) for i in cache.item_ids]
    tag_lists = [tags for _, tags in parsed]
    vocab = ht.build_vocab(tag_lists, cfg["hashtag_min_videos"])
    vocab_index = {t: i for i, t in enumerate(vocab)}
    freq = frequency(behavior.users_for(None), index)
    fold_freq = {k: frequency(behavior.users_for(k), index) for k in range(cfg["folds"])}
    likes_views = read_likes_views(data_root / "microlens_official" / "50k" / "MicroLens-50k_likes_and_views.txt")
    category_of = read_categories(data_root / "microlens_official" / "100k" / "tags_to_summary.csv")
    category = [category_of.get(int(i)) for i in cache.item_ids]
    present = Counter(c for c in category if c)
    categories = [None, *sorted(present, key=lambda c: (-present[c], c))]  # id 0 = unknown
    category_index = {c: i for i, c in enumerate(categories)}

    import pandas as pd

    table = pd.DataFrame({
        "item_id": cache.item_ids,
        "row": np.arange(len(cache.item_ids), dtype=np.int64) + ROW_OFFSET,
        "title": [titles[int(i)] for i in cache.item_ids],
        "title_body": [body for body, _ in parsed],
        "hashtags": tag_lists,
        "hashtag_ids": [ht.vocab_ids(tags, vocab_index) for tags in tag_lists],
        "train_freq": freq,
        "freq_bucket": np.floor(np.log2(1 + freq)).astype(np.int64),
        "category": category,
        "category_id": np.asarray([category_index.get(c, 0) for c in category], dtype=np.int64),
        "has_cover": cache.has_image,
        "has_frames": np.zeros(len(cache.item_ids), dtype=bool),
        "likes": pd.array([likes_views.get(int(i), (None, None))[0] for i in cache.item_ids], dtype="Int64"),
        "views": pd.array([likes_views.get(int(i), (None, None))[1] for i in cache.item_ids], dtype="Int64"),
    })
    for k, values in fold_freq.items():
        table[f"train_freq_fold{k}"] = values

    items_root.mkdir(parents=True, exist_ok=True)
    table_path = items_root / "item_table.parquet"
    table.to_parquet(table_path, index=False)
    inputs = {"titles": sha256(titles_path), "train.tsv": sha256(dataset_dir / "train.tsv"), **cache.sha256}
    common = {**sidecar(cfg), "seed": cfg["seed"], "split": "train", "inputs_sha256": inputs}
    save_json(items_root / "item_table.meta.json", {
        **contracts.provenance(), **common, "fold": None, "n_items": int(len(table)),
        "row_offset": ROW_OFFSET, "columns": list(table.columns), "sha256": sha256(table_path),
        "categories": categories, "items_with_category": int(sum(c is not None for c in category)),
        "note": "row = model row (0 PAD, 1 UNKNOWN); likes/views = global snapshot, ablation only"})

    from scipy import sparse

    tag_dir = items_root / "hashtags"
    tag_dir.mkdir(parents=True, exist_ok=True)
    bow = ht.bag_of_words(tag_lists, vocab)
    sparse.save_npz(tag_dir / "bow.npz", bow)
    np.save(tag_dir / "item_ids.npy", cache.item_ids)
    save_json(tag_dir / "vocab.json", vocab)
    tagged = np.asarray(bow[:, 1:].sum(axis=1)).ravel() > 0
    save_json(tag_dir / "meta.json", {
        **contracts.provenance(), **common, "fold": None, "n_items": int(len(cache.item_ids)),
        "vocab_size": len(vocab), "min_videos": cfg["hashtag_min_videos"],
        "distinct_tags": int(len({t for tags in tag_lists for t in tags})),
        "items_with_any_tag": int(sum(bool(t) for t in tag_lists)),
        "items_with_vocab_tag": int(tagged.sum()),
        "sha256": {n: sha256(tag_dir / n) for n in ("bow.npz", "item_ids.npy", "vocab.json")},
        "note": "bow column 0 = UNK (out-of-vocabulary tag present)"})

    vectors = {"text_clip": cache.text, "cover_clip": cache.image, "fusion_clip": cache.fusion()}
    for name, matrix in vectors.items():
        unit = matrix / np.maximum(np.linalg.norm(matrix, axis=1, keepdims=True), 1e-12)
        contracts.write_vectors(items_root / "vectors" / name, cache.item_ids, unit,
                                {"name": name, "source": f"CLIP ViT-B/32 cache ({cfg['clip_cache']})",
                                 **common, "fold": None, "l2_normalized": True, "uses_behavior": False})
    summary = {"n_items": int(len(table)), "vocab_size": len(vocab),
               "items_with_vocab_tag": int(tagged.sum()), "train_interactions": int(freq.sum()),
               "items_never_in_train": int((freq == 0).sum()), "vectors": sorted(vectors)}
    save_json(items_root / "build_summary.json", summary)
    return summary


def load_table(items_root: Path):
    import pandas as pd

    table = pd.read_parquet(Path(items_root) / "item_table.parquet")
    table["hashtags"] = table["hashtags"].map(list)
    table["hashtag_ids"] = table["hashtag_ids"].map(lambda v: [int(x) for x in v])
    return table


def load_vocab(items_root: Path) -> list[str]:
    return json.loads((Path(items_root) / "hashtags" / "vocab.json").read_text(encoding="utf-8"))
