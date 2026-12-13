"""Cross-fitted LightGBM reranking on natural MicroLens candidates."""
from __future__ import annotations

import random
from collections import Counter
from dataclasses import dataclass
from time import perf_counter

import numpy as np

from mmrr.artifacts import load_json, new_directory, save_json, save_jsonl, sha256, verified_sidecar
from mmrr.behavior import ROUTE_WEIGHTS, BehaviorIndex, behavior_candidate_record
from mmrr.data.loaders import load_sequences, read_interactions
from mmrr.data.prefixes import user_folds
from mmrr.data.schema import Sequence
from mmrr.eval.experiment import natural_rows
from mmrr.eval.ranking import rerank_record
from mmrr.interest import retrieve_interest
from mmrr.io import read_jsonl
from mmrr.multiroute import V2_METHODS
from mmrr.paths import DATA_ROOT
from mmrr.prepare import CLIP_ARRAYS, behavior_training_rows, clip_modalities, clip_vectors, replay_clip_candidates

FEATURES = (
    "rrf_score", "rrf_rank", "history_length", "train_user_frequency",
    "clip_score", "clip_rank", "covisit_score", "covisit_rank",
    "transition_score", "transition_rank", "last_transition",
    "title_last", "title_max", "cover_last", "cover_max",
)


@dataclass(frozen=True)
class ClipFeatures:
    item_rows: dict
    text: np.ndarray
    images: np.ndarray
    hashes: dict

    @classmethod
    def from_cache(cls, cache):
        ids, text, images = clip_modalities(cache)
        hashes = {f"{name}.npy": sha256(cache / f"{name}.npy") for name in CLIP_ARRAYS}
        return cls({item: row for row, item in enumerate(ids.tolist())}, text, images, hashes)


def rank_features(row, clip, behavior):
    items = row["candidates"]
    history = row["history"]
    last = history[-1]
    query_rows = [clip.item_rows[item] for item in history]
    item_rows = [clip.item_rows[item] for item in items]
    columns = [row["scores"], np.arange(1, len(items) + 1), [len(history)] * len(items),
               [behavior.frequency[item] for item in items]]
    for route in ROUTE_WEIGHTS:
        columns.extend((row["route_scores"][route], row["route_ranks"][route]))
    outgoing = behavior.edges["transition"].get(last, {})
    columns.append([outgoing[item] / (behavior.normalizers[last] * behavior.normalizers[item])
                    if item in outgoing else 0.0 for item in items])
    for modality in (clip.text, clip.images):
        similarity = np.einsum("id,jd->ij", modality[item_rows], modality[query_rows])
        columns.extend((similarity[:, -1], similarity.max(axis=1)))
    return np.stack([np.asarray(column, dtype=np.float32) for column in columns], axis=1)


def ranking_folds(observations, queries, folds, seed, catalog):
    for index, holdout in enumerate(user_folds(observations, folds, seed), 1):
        behavior = BehaviorIndex((items for user, items in observations.items() if user not in holdout), catalog)
        yield index, behavior, len(observations) - len(holdout), [(seq, route) for seq, route in queries if seq.user in holdout]


def candidate_folds(observations, queries, k, folds, seed, catalog):
    def records(group, behavior):
        return (behavior_candidate_record(seq, behavior, "hybrid", k, content) for seq, content in group)

    for index, behavior, fit_users, group in ranking_folds(observations, queries, folds, seed, catalog):
        yield index, behavior, fit_users, records(group, behavior)


def cross_fitted_examples(observations, queries, k, folds, seed, clip):
    features, labels, stats = [], [], []
    for index, behavior, fit_users, rows in candidate_folds(observations, queries, k, folds, seed, clip.item_rows.keys()):
        total = hits = 0
        for row in rows:
            total += 1
            if row["target_rank"] is None:
                continue
            hits += 1
            features.append(rank_features(row, clip, behavior))
            group_labels = np.zeros(k, dtype=np.int32)
            group_labels[row["target_rank"] - 1] = 1
            labels.append(group_labels)
        stats.append({"fold": index, "behavior_fit_users": fit_users,
                      "queries": total, "queries_with_positive": hits})
        print(f"Fold {index}/{folds}: {hits}/{total} targets retrieved", flush=True)
    if not labels:
        raise ValueError("No cross-fitted training candidate list contains a relevant item")
    return np.concatenate(features), np.concatenate(labels), np.full(len(labels), k, dtype=np.int32), stats


def fit_booster(x, y, groups, *, seed, rounds, threads):
    import lightgbm as lgb

    params = {"objective": "lambdarank", "metric": "ndcg", "eval_at": [10, 20],
              "lambdarank_truncation_level": 23, "learning_rate": 0.05,
              "num_leaves": 15, "min_data_in_leaf": 60, "lambda_l2": 1.0,
              "deterministic": True, "force_col_wise": True,
              "num_threads": threads, "seed": seed, "verbosity": -1}
    train_set = lgb.Dataset(x, label=y, group=groups, feature_name=list(FEATURES))
    return lgb.train(params, train_set, num_boost_round=rounds), params


def ranker_training_inputs(dataset, cache, clip_manifest, training_k=None):
    train_hash = sha256(DATA_ROOT / dataset / "train.tsv")
    observations = dict(read_interactions(dataset, "train"))
    selected, candidate_hash = behavior_training_rows(dataset, train_hash, clip_manifest)
    clip = ClipFeatures.from_cache(cache)
    clip_meta = verified_sidecar(clip_manifest, "manifest_sha256")
    if any(clip_meta["source_sha256"].get(name) != digest for name, digest in clip.hashes.items()):
        raise ValueError("Ranker feature vectors differ from the CLIP training cache")
    k = clip_meta["k"] if training_k is None else training_k
    if not 2 <= k <= clip_meta["k"]:
        raise ValueError("Ranking training budget must be between two and the available CLIP depth")
    sequences = [Sequence(user, items[-6:-1], items[-1]) for user, items in selected.items()]
    source_hashes = {"train.tsv": train_hash, **clip.hashes}
    queries = list(replay_clip_candidates(clip_manifest, dataset, "train", sequences,
                                          clip.item_rows.keys(), source_hashes, k))
    return observations, queries, k, clip, source_hashes, candidate_hash


def fit_ranker(dataset, cache, clip_manifest, output, *, folds, seed, rounds, threads, training_k=None):
    import lightgbm as lgb

    with new_directory(output) as stage:
        observations, queries, k, clip, source_hashes, candidate_hash = ranker_training_inputs(
            dataset, cache, clip_manifest, training_k)
        start = perf_counter()
        x, y, groups, stats = cross_fitted_examples(observations, queries, k, folds, seed, clip)
        features_seconds = perf_counter() - start
        start = perf_counter()
        booster, params = fit_booster(x, y, groups, seed=seed, rounds=rounds, threads=threads)
        fit_seconds = perf_counter() - start
        model = stage / "model.txt"
        model.write_text(booster.model_to_string(), encoding="utf-8")
        save_json(stage / "ranker.json", {
            "dataset": dataset, "k": k, "seed": seed, "folds": stats,
            "n_training_candidates": len(y), "n_training_queries": len(groups), "n_queries_sampled": len(queries),
            "n_behavior_training_users": len(observations),
            "features": list(FEATURES), "training_clip_manifest_sha256": candidate_hash,
            "source_sha256": source_hashes, "model_sha256": sha256(model),
            "lightgbm": lgb.__version__, "params": params, "rounds": rounds,
            "feature_seconds": features_seconds, "fit_seconds": fit_seconds,
            "gain_importance": dict(zip(FEATURES, booster.feature_importance(importance_type="gain").tolist(),
                                        strict=True)),
        }, meta=True)


def rank_manifest(dataset, cache, manifest, ranker, output, *, benchmark_users, allow_larger_budget=False):
    from mmrr.score import latency_summary

    meta = verified_sidecar(manifest, "manifest_sha256")
    clip = ClipFeatures.from_cache(cache)
    booster, training = load_lightgbm(dataset, clip, ranker)
    train_hash = sha256(DATA_ROOT / dataset / "train.tsv")
    v2 = meta["method"] in V2_METHODS
    if (meta["dataset"] != dataset or meta["split"] not in ("val", "test")
            or not (meta["method"] == "hybrid" or v2)
            or meta["k"] < 2 or (meta["k"] > training["k"] and not allow_larger_budget)
            or meta["source_sha256"].get("train.tsv") != train_hash
            or meta["source_sha256"].get("item_ids.npy") != clip.hashes["item_ids.npy"]
            or meta["n_behavior_train_users"] != training["n_behavior_training_users"]
            or meta["behavior_train_manifest_sha256"] is not None):
        raise ValueError("Ranker scoring needs a natural V1 hybrid or V2 manifest from the full training split")
    if v2 and any(meta["source_sha256"].get(name) != digest for name, digest in clip.hashes.items()):
        raise ValueError("V2 E1 requires the same frozen CLIP cache for retrieval and ranking")
    rows = list(natural_rows(read_jsonl(manifest), allow_empty_candidates=v2).values())
    lengths = [len(row["candidates"]) for row in rows]
    k = meta["k"]
    min_candidates = 0 if v2 else k
    if len(rows) != meta["n_users"] or any(not min_candidates <= n <= k for n in lengths):
        raise ValueError("Candidate manifest size differs from its metadata")
    observations = read_interactions(dataset, "train")
    behavior = BehaviorIndex((items for _, items in observations), clip.item_rows.keys())

    def timed_query(row):
        start = perf_counter()
        scores = booster.predict(rank_features(row, clip, behavior), num_threads=1) if row["candidates"] else []
        rerank_record(row, scores)
        return perf_counter() - start

    with new_directory(output) as stage:
        start = perf_counter()
        if any(lengths):
            features = np.concatenate([rank_features(row, clip, behavior) for row in rows if row["candidates"]])
            predictions = booster.predict(features, num_threads=1)
        else:
            predictions = np.empty(0)
        scores = np.split(predictions, np.cumsum(lengths[:-1]))
        score_file = stage / "scores.jsonl"
        save_jsonl(score_file, (rerank_record(row, score) for row, score in zip(rows, scores, strict=True)))
        batch_seconds = perf_counter() - start
        latency = None
        if benchmark_users:
            for row in rows[:5]:
                timed_query(row)
            sample = np.linspace(0, len(rows) - 1, min(benchmark_users, len(rows)), dtype=int)
            latency = latency_summary([timed_query(rows[i]) for i in sample]) | {"n_users": len(sample)}
        save_json(stage / "scores.meta.json", {
            "dataset": dataset, "split": meta["split"], "n_users": len(rows), "k": k,
            "candidate_sha256": meta["manifest_sha256"], "model_sha256": training["model_sha256"],
            "sha256": sha256(score_file), "batch_seconds": batch_seconds, "ranker_cpu_latency": latency,
            "training_k": training["k"], "sequence_model_sha256": meta.get("sequence_model_sha256"),
            **({"tower_model_sha256": meta["tower_model_sha256"]} if v2 else {}),
        }, meta=True)


def load_lightgbm(dataset, clip, ranker):
    import lightgbm as lgb

    model = ranker / "model.txt"
    meta = load_json(ranker / "ranker.json")
    train_hash = sha256(DATA_ROOT / dataset / "train.tsv")
    if (meta["dataset"] != dataset or meta["features"] != list(FEATURES)
            or meta["source_sha256"] != {"train.tsv": train_hash, **clip.hashes}
            or meta["model_sha256"] != sha256(model)):
        raise ValueError("Ranker model, training data or feature cache differ from its metadata")
    return lgb.Booster(model_str=model.read_text(encoding="utf-8")), meta


def benchmark_hybrid(dataset, cache, ranker, k, *, sequence_model, users, warmup, seed):
    from mmrr.score import latency_summary

    clip = ClipFeatures.from_cache(cache)
    booster, meta = load_lightgbm(dataset, clip, ranker)
    behavior = BehaviorIndex((items for _, items in read_interactions(dataset, "train")), clip.item_rows.keys())
    ids, vectors = clip_vectors(cache)
    sequence_search = None
    if sequence_model is not None:
        from mmrr.sequence import SequenceSearch

        sequence_search = SequenceSearch(dataset, cache, sequence_model)
    sample = random.Random(seed).sample(load_sequences(dataset, "val"), users + warmup)
    times = []
    for seq in sample:
        start = perf_counter()
        _, items, scores = next(retrieve_interest([seq], ids, vectors, k=k, lookup=clip.item_rows))
        route = next(sequence_search.retrieve([seq], k)) if sequence_search else None
        row = behavior_candidate_record(seq, behavior, "hybrid", k, dict(zip(items, scores, strict=True)),
                                        sasrec=route)
        retrieved = perf_counter()
        predictions = booster.predict(rank_features(row, clip, behavior), num_threads=1)
        rerank_record(row, predictions)
        end = perf_counter()
        times.append((retrieved - start, end - retrieved, end - start))
    return {
        "dataset": dataset, "split": "val", "k": k, "n_users": users, "warmup": warmup, "seed": seed,
        "model_sha256": meta["model_sha256"], "sequence_model_sha256": sequence_search.hash if sequence_search else None,
        **{name: latency_summary([row[i] for row in times[warmup:]])
           for i, name in enumerate(("retrieval", "ranker", "end_to_end"))},
    }
