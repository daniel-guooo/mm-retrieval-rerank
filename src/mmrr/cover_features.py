"""Versioned ranking features derived from offline Qwen cover metadata."""
from __future__ import annotations

import hashlib
import json
import tarfile

import numpy as np

from mmrr.artifacts import load_json, new_directory, save_json, sha256
from mmrr.data.loaders import dataset_dir, read_titles
from mmrr.retrieval import normalize

CHANNELS = ("semantic", "ocr")
FEATURES = tuple(f"cover_{channel}_{stat}" for channel in CHANNELS for stat in ("last", "max"))


def read_pilot(path):
    with tarfile.open(path, "r:gz") as archive:
        params = json.load(archive.extractfile("config.json"))
        summary = json.load(archive.extractfile("summary.json"))
        rows = [json.loads(line) for line in archive.extractfile("features.jsonl")]
        failures = [json.loads(line) for line in archive.extractfile("failures.jsonl")]
    selected = {row["item_id"] for row in [*rows, *failures]}
    if (params.get("schema_version") != 2 or len(selected) != len(rows) + len(failures)
            or len(selected) != summary["selected"] or len(rows) != summary["valid"]
            or len(failures) != summary["failed"]):
        raise ValueError("Expected a complete schema-2 cover archive with one result per selected item")
    return params, rows, selected


def text_vectors(documents, width, seed):
    from sklearn.decomposition import TruncatedSVD
    from sklearn.feature_extraction.text import TfidfVectorizer

    vectors = np.zeros((len(documents), width), dtype=np.float32)
    present = [i for i, text in enumerate(documents) if len(text) >= 2]
    if present:
        tfidf = TfidfVectorizer(analyzer="char", ngram_range=(2, 4), dtype=np.float32, max_features=200_000)
        matrix = tfidf.fit_transform(documents[i] for i in present)
        if matrix.shape[1] <= width:
            features = matrix.toarray()
        else:
            features = TruncatedSVD(n_components=min(width, len(present)), random_state=seed).fit_transform(matrix)
        vectors[present, :features.shape[1]] = normalize(features)
    return vectors


def build_cover_features(dataset, cache, archive, output, *, width, seed):
    ids_path = cache / "item_ids.npy"
    ids = np.load(ids_path, allow_pickle=False)
    if ids.ndim != 1 or ids.size == 0 or ids.dtype.kind not in "iu" or np.any(ids[1:] <= ids[:-1]):
        raise ValueError("Expected the frozen, sorted item ID table")
    item_rows = {item: index for index, item in enumerate(ids.tolist())}
    params, rows, selected = read_pilot(archive)
    titles = read_titles(dataset)
    titles_file = next(dataset_dir(dataset).glob("*_titles.csv"))
    if not selected <= item_rows.keys() or params["titles_sha256"] != sha256(titles_file):
        raise ValueError("Cover archive does not match the frozen catalog or title data")
    semantic, ocr = [""] * len(ids), [""] * len(ids)
    discarded_ocr = 0
    for row in rows:
        item = row["item_id"]
        title = " ".join(titles.get(item, "").split())
        if row["source"]["title_sha256"] != hashlib.sha256(title.encode()).hexdigest():
            raise ValueError(f"Title source differs for item {item}")
        index = item_rows[item]
        semantic[index] = " ".join(" ".join(field.split()) for field in
                                   (row["topic"], row["description"], *row["entities"]) if field)
        text = " ".join((row["cover_text"] or "").split())
        if row["has_cover"] and sum(character.isalpha() for character in text) >= 2:
            ocr[index] = text
        else:
            discarded_ocr += bool(text)
    vectors = np.stack([text_vectors(docs, width, seed) for docs in (semantic, ocr)])
    if not vectors.any():
        raise ValueError("No usable cover features")
    with new_directory(output) as stage:
        path = stage / "vectors.npy"
        np.save(path, vectors, allow_pickle=False)
        meta = {"dataset": dataset, "item_ids_sha256": sha256(ids_path), "archive_sha256": sha256(archive),
                "generation": params, "vectors_sha256": sha256(path), "channels": list(CHANNELS),
                "method": "character_2_to_4gram_tfidf_svd", "width": width, "seed": seed,
                "n_items": len(ids), "n_selected": len(selected), "n_generated": len(rows),
                "n_present": dict(zip(CHANNELS, np.any(vectors, axis=-1).sum(axis=-1).tolist(), strict=True)),
                "ocr_texts_filtered": discarded_ocr}
        save_json(stage / "meta.json", meta, meta=True)
    return meta


def validate_vectors(vectors, n_items):
    if (vectors.ndim != 3 or vectors.shape[:2] != (len(CHANNELS), n_items) or vectors.shape[-1] < 1
            or vectors.dtype != np.float32 or not np.isfinite(vectors).all()):
        raise ValueError("Invalid catalog-aligned semantic vectors")


def load_cover_features(directory, dataset, clip):
    meta = load_json(directory / "meta.json")
    path = directory / "vectors.npy"
    if (meta["dataset"] != dataset or meta["channels"] != list(CHANNELS)
            or meta["item_ids_sha256"] != clip.hashes["item_ids.npy"] or meta["vectors_sha256"] != sha256(path)):
        raise ValueError("Cover cache differs from the ranking catalog or its manifest")
    vectors = np.load(path, allow_pickle=False)
    validate_vectors(vectors, len(clip.item_rows))
    return vectors, meta


def cover_similarities(vectors, history, candidates):
    columns = []
    for channel in vectors:
        viewed = channel[history.clip(min=0)]
        items = channel[candidates]
        scores = np.einsum("bkd,bhd->bkh", items, viewed)
        valid = (history >= 0) & np.any(viewed, axis=-1)
        scores = np.where(np.any(items, axis=-1)[..., None] & valid[:, None, :], scores, -np.inf)
        last, best = scores[..., -1], scores.max(axis=-1)
        columns.extend((np.where(np.isfinite(last), last, np.nan), np.where(np.isfinite(best), best, np.nan)))
    return np.stack(columns, axis=-1)
