"""Create natural interest manifests and matched pointwise training examples."""
from __future__ import annotations

import math
import random
from collections import Counter
from itertools import repeat
from pathlib import Path
from time import perf_counter

import numpy as np

from mmrr.artifacts import new_directory, require_new, save_json, save_jsonl, sha256, verified_sidecar
from mmrr.behavior import (
    HISTORY_DECAY, ROUTE_WEIGHTS, RRF_CONSTANT, TRANSITION_WINDOW, BehaviorIndex, behavior_candidate_record,
)
from mmrr.data.loaders import load_sequences, read_interactions
from mmrr.eval.experiment import natural_rows
from mmrr.eval.ranking import candidate_record
from mmrr.interest import retrieve_interest
from mmrr.io import read_jsonl
from mmrr.paths import DATA_ROOT
from mmrr.retrieval import item_vectors

CLIP_ARRAYS = ("item_ids", "item_text", "item_img", "item_has_img")


def clip_modalities(cache: Path):
    ids, text, images, mask = (
        np.load(cache / f"{name}.npy", allow_pickle=False) for name in CLIP_ARRAYS
    )
    if (ids.ndim != 1 or ids.dtype.kind not in "iu" or len(ids) < 2
            or np.any(ids[1:] <= ids[:-1]) or text.shape != (len(ids), 512)
            or images.shape != text.shape or mask.shape != ids.shape or mask.dtype != np.bool_):
        raise ValueError("Invalid CLIP catalog arrays")
    if not mask.all():
        raise ValueError("The interest experiment requires complete image embeddings (use MicroLens)")
    if not all(np.allclose(np.linalg.norm(x, axis=1), 1, atol=1e-5) for x in (text, images)):
        raise ValueError("Expected finite, normalized CLIP embeddings")
    return ids, text, images


def clip_vectors(cache: Path, alpha: float = 0.5):
    ids, text, images = clip_modalities(cache)
    return ids, item_vectors(text, images, "fusion", alpha)


def export_candidates(dataset, split, cache, output, k, batch_size, max_users):
    meta = output.with_suffix(".meta.json")
    require_new(output, meta)
    ids, vectors = clip_vectors(cache)
    sequences = load_sequences(dataset, split)
    n_total = len(sequences)
    sequences = sequences[:max_users]
    if not sequences or not {i for seq in sequences for i in [*seq.history, seq.target]} <= set(ids.tolist()):
        raise ValueError("Empty split or data IDs missing from the CLIP cache")

    def records():
        for seq, items, scores in retrieve_interest(sequences, ids, vectors, k=k, batch_size=batch_size):
            if len(items) != k:
                raise ValueError(f"Fewer than {k} eligible candidates for {seq.user}")
            yield candidate_record(seq, items, scores)

    count = save_jsonl(output, records())
    save_json(meta, {
        "dataset": dataset, "split": split, "method": "max_last_025", "alpha": 0.5,
        "k": k, "n_users": count, "n_users_total": n_total, "n_items": len(ids),
        "source_sha256": {
            f"{split}.tsv": sha256(DATA_ROOT / dataset / f"{split}.tsv"),
            **{f"{name}.npy": sha256(cache / f"{name}.npy") for name in CLIP_ARRAYS},
        },
        "manifest_sha256": sha256(output),
    }, meta=True)
    return count


def behavior_training_rows(dataset, source_hash, train_manifest):
    observations = dict(read_interactions(dataset, "train"))
    if train_manifest is None:
        return observations, None
    meta = verified_sidecar(train_manifest, "manifest_sha256")
    if (meta["dataset"] != dataset or meta["split"] != "train"
            or meta["source_sha256"]["train.tsv"] != source_hash):
        raise ValueError("Behavior fitting requires a manifest from this training split")
    selected = {}
    for row in read_jsonl(train_manifest):
        user = row["user"]
        items = observations.get(user)
        if (user in selected or items is None or len(items) < 2
                or items[-6:-1] != row["history"] or items[-1] != row["target"]):
            raise ValueError(f"Training manifest user does not match train.tsv: {user}")
        selected[user] = items
    if len(selected) != meta["n_users"]:
        raise ValueError("Behavior training user count differs from the manifest metadata")
    return selected, meta["manifest_sha256"]


def replay_clip_candidates(path, dataset, split, sequences, catalog, source_hashes, k):
    meta = verified_sidecar(path, "manifest_sha256")
    if (meta["dataset"], meta["split"], meta["method"]) != (dataset, split, "max_last_025"):
        raise ValueError("CLIP replay requires a max_last_025 manifest from the same dataset and split")
    for field in (f"{split}.tsv", "item_ids.npy"):
        if meta["source_sha256"].get(field) != source_hashes[field]:
            raise ValueError(f"CLIP replay source mismatch: {field}")
    rows = natural_rows(read_jsonl(path))
    if len(rows) != meta["n_users"] or k > meta["k"]:
        raise ValueError("CLIP replay requires the recorded users and at least K candidates per user")
    for sequence in sequences:
        row = rows.get(sequence.user)
        if (row is None or row["history"] != sequence.history or row["target"] != sequence.target
                or len(row["candidates"]) != meta["k"] or len(row["scores"]) != meta["k"]
                or not all(map(math.isfinite, row["scores"])) or not set(row["candidates"]) <= catalog):
            raise ValueError(f"Invalid CLIP replay candidates for {sequence.user}")
        yield sequence, dict(zip(row["candidates"][:k], row["scores"][:k], strict=True))


def export_behavior_candidates(dataset, split, cache, output, k, batch_size, max_users, *,
                               retriever, train_manifest=None, clip_manifest=None,
                               sequence_model=None, benchmark_users=0):
    meta_path = output.with_suffix(".meta.json")
    require_new(output, meta_path)
    if split not in ("val", "test"):
        raise ValueError("Behavior manifests here are for evaluation; training needs user-fold candidates")
    if clip_manifest is not None and retriever != "hybrid":
        raise ValueError("Only the hybrid retriever uses a CLIP manifest")
    if sequence_model is not None and (retriever != "hybrid" or train_manifest is not None):
        raise ValueError("Use the full training split and hybrid retrieval with SASRec")
    if benchmark_users and clip_manifest is not None:
        raise ValueError("Retrieval timing requires live CLIP retrieval")
    id_path = cache / "item_ids.npy"
    ids = np.load(id_path, allow_pickle=False)
    if ids.ndim != 1 or ids.dtype.kind not in "iu" or np.any(ids[1:] <= ids[:-1]):
        raise ValueError("Expected unique ascending CLIP catalog IDs")
    catalog = set(ids.tolist())
    sequences = load_sequences(dataset, split)
    n_total = len(sequences)
    sequences = sequences[:max_users]
    if not 1 <= k <= len(catalog) or not sequences or any(
        not {*sequence.history, sequence.target} <= catalog for sequence in sequences
    ):
        raise ValueError("Invalid K, empty split or evaluation items missing from the catalog")

    data = DATA_ROOT / dataset
    sources = {name: sha256(data / name) for name in ("train.tsv", f"{split}.tsv")}
    sources["item_ids.npy"] = sha256(id_path)
    training, train_hash = behavior_training_rows(dataset, sources["train.tsv"], train_manifest)
    if not training or any(sequence.user in training for sequence in sequences):
        raise ValueError("Behavior fitting requires training users disjoint from the evaluation users")
    index = BehaviorIndex(training.values(), catalog)
    sequence_search = None
    if sequence_model is not None:
        from mmrr.sequence import SequenceSearch

        sequence_search = SequenceSearch(dataset, cache, sequence_model)

    if clip_manifest is not None:
        query_routes = replay_clip_candidates(clip_manifest, dataset, split, sequences, catalog, sources, k)
        sources["clip_manifest"] = sha256(clip_manifest)
    elif retriever == "hybrid":
        _, vectors = clip_vectors(cache)
        sources.update({f"{name}.npy": sha256(cache / f"{name}.npy") for name in CLIP_ARRAYS})
        query_routes = ((seq, dict(zip(items, scores, strict=True))) for seq, items, scores in
                        retrieve_interest(sequences, ids, vectors, k=k, batch_size=batch_size))
    else:
        query_routes = ((seq, None) for seq in sequences)

    route_hits = Counter()
    sequence_routes = sequence_search.retrieve(sequences, k, batch_size) if sequence_search else repeat(None, len(sequences))
    count = save_jsonl(output, (behavior_candidate_record(seq, index, retriever, k, clip,
                                                         sasrec=route, route_hits=route_hits)
                               for (seq, clip), route in zip(query_routes, sequence_routes, strict=True)))
    latency = None
    if benchmark_users:
        from mmrr.score import latency_summary

        lookup = {int(item): row for row, item in enumerate(ids)}
        sample = random.Random(2025).sample(sequences, min(benchmark_users + 5, len(sequences)))
        times = []
        for seq in sample:
            start = perf_counter()
            clip = None
            if retriever == "hybrid":
                _, items, scores = next(retrieve_interest([seq], ids, vectors, k=k, lookup=lookup))
                clip = dict(zip(items, scores, strict=True))
            route = next(sequence_search.retrieve([seq], k)) if sequence_search else None
            behavior_candidate_record(seq, index, retriever, k, clip, sasrec=route)
            times.append(perf_counter() - start)
        timed = times[min(5, len(times) - 1):]
        latency = latency_summary(timed) | {"n_users": len(timed), "seed": 2025}
    save_json(meta_path, {
        "dataset": dataset, "split": split, "method": retriever, "k": k, "n_users": count,
        "n_users_total": n_total, "n_items": len(catalog), "n_behavior_train_users": len(training),
        "behavior_train_manifest_sha256": train_hash, "source_sha256": sources,
        "history_decay": HISTORY_DECAY, "transition_window": TRANSITION_WINDOW,
        "rrf": {"constant": RRF_CONSTANT, "weights": ROUTE_WEIGHTS | ({"sasrec": 1} if sequence_search else {})}
        if retriever == "hybrid" else None,
        "route_hits_at_k": dict(route_hits), "retrieval_cpu_latency": latency,
        "sequence_model_sha256": sequence_search.hash if sequence_search else None,
        "manifest_sha256": sha256(output),
    }, meta=True)
    return count


def matched_training_rows(candidates, observations, item_ids, *, seed, negatives, rank_low, rank_high):
    """Build matched datasets with exactly one positive and N negatives per retained user."""
    random_rng = random.Random(seed)
    retrieved_rng = random.Random(seed)
    items = sorted(set(item_ids))
    for record in candidates:
        user, target = record["user"], record["target"]
        observed = observations[user]
        if observed[-1] != target or observed[-6:-1] != record["history"]:
            raise ValueError(f"Training candidate does not match train.tsv: {user}")
        exclude = set(observed)
        ranked = [(i, rank) for rank, i in enumerate(record["candidates"], 1)
                  if rank_low <= rank <= rank_high and i not in exclude]
        if len(ranked) < negatives or len(items) - len(exclude) < negatives:
            continue
        retrieved = retrieved_rng.sample(ranked, negatives)
        random_items = []
        random_exclude = exclude.copy()
        while len(random_items) < negatives:
            item = random_rng.choice(items)
            if item not in random_exclude:
                random_items.append(item)
                random_exclude.add(item)
        natural_ranks = {item: rank for rank, item in enumerate(record["candidates"], 1)}
        common = {"user": user, "history": record["history"], "target": target}
        yield (
            {**common, "negatives": [{"item": item, "rank": natural_ranks.get(item)} for item in random_items]},
            {**common, "negatives": [{"item": item, "rank": rank} for item, rank in retrieved]},
        )


def pointwise_examples(users):
    """Produce both SFT labels and one-token DPO preferences with HaRS anchor IDs."""
    for row in users:
        target = row["target"]
        common = {"user": row["user"], "history": row["history"], "positive_item": target}
        yield {
            **common, "candidate": target, "chosen": "Yes", "rejected": "No",
            "negative_item": row["negatives"][0]["item"], "retrieval_rank": None,
        }
        for neg in row["negatives"]:
            yield {
                **common, "candidate": neg["item"], "chosen": "No", "rejected": "Yes",
                "negative_item": neg["item"], "retrieval_rank": neg["rank"],
            }


def prepare_training(dataset, candidates, cache, output_dir, seed, negatives, rank_low, rank_high):
    require_new(output_dir)
    meta = verified_sidecar(candidates, "manifest_sha256")
    if meta["dataset"] != dataset or meta["split"] != "train" or meta["method"] != "max_last_025":
        raise ValueError("Use an interest manifest generated from this dataset's training split")
    split_hash = sha256(DATA_ROOT / dataset / "train.tsv")
    id_path = cache / "item_ids.npy"
    if meta["source_sha256"]["train.tsv"] != split_hash or meta["source_sha256"]["item_ids.npy"] != sha256(id_path):
        raise ValueError("Training data or catalog IDs differ from the candidate manifest")
    if not 1 <= negatives <= rank_high - rank_low + 1 or not 1 <= rank_low <= rank_high <= meta["k"]:
        raise ValueError("Negative count and rank band must fit the manifest cutoff")
    records = list(read_jsonl(candidates))
    if len(records) != meta["n_users"] or len({row["user"] for row in records}) != len(records):
        raise ValueError("Invalid candidate users")
    ids = np.load(id_path, allow_pickle=False).tolist()
    observations = dict(read_interactions(dataset, "train"))
    pairs = list(matched_training_rows(records, observations, ids, seed=seed, negatives=negatives,
                                       rank_low=rank_low, rank_high=rank_high))
    if not pairs:
        raise ValueError("No users have enough eligible negatives in the requested rank band")
    with new_directory(output_dir) as stage:
        for index, strategy in enumerate(("random", "retrieved")):
            path = stage / f"{strategy}.jsonl"
            count = save_jsonl(path, pointwise_examples(pair[index] for pair in pairs))
            save_json(path.with_suffix(".meta.json"), {
                "dataset": dataset, "split": "train", "strategy": strategy, "seed": seed,
                "rank_band": [rank_low, rank_high], "negatives": negatives, "n_users": len(pairs),
                "n_dropped_users": len(records) - len(pairs), "n_examples": count,
                "train_sha256": split_hash, "candidate_sha256": meta["manifest_sha256"],
                "catalog_ids_sha256": meta["source_sha256"]["item_ids.npy"], "sha256": sha256(path),
            }, meta=True)
    return len(pairs)
