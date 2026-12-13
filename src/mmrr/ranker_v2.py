"""Training and scoring for the V2 candidate-aware reranker."""
from __future__ import annotations

import math
from time import perf_counter

import numpy as np
import torch

from mmrr.artifacts import load_json, new_directory, save_json, save_jsonl, sha256, verified_sidecar
from mmrr.behavior import BehaviorIndex
from mmrr.cover_features import (
    CHANNELS as COVER_CHANNELS, FEATURES as COVER_FEATURES, cover_similarities, load_cover_features, validate_vectors,
)
from mmrr.data.loaders import dataset_dir, load_sequences, read_interactions
from mmrr.eval.experiment import natural_rows
from mmrr.eval.ranking import candidate_record, rerank_record
from mmrr.io import read_jsonl
from mmrr.models.interest_ranker import InterestRanker, ranking_loss
from mmrr.multiroute import V2_METHODS
from mmrr.ranker import FEATURES, ClipFeatures, candidate_folds, rank_features, ranker_training_inputs, ranking_folds
from mmrr.retrieval import item_vectors, normalize
from mmrr.retrieval_v2 import align_routes, merge_routes, validate_tower_quota
from mmrr.score import latency_summary
from mmrr.tower import TowerCatalog, TowerSearch

SCHEMA = 1
TOWER_FEATURES = ("two_tower_zscore", "two_tower_rank_percentile")
LOG_FEATURES = [i for i, name in enumerate(FEATURES) if name.endswith("_rank") or name == "train_user_frequency"]
LOG_FEATURE_NAMES = [FEATURES[i] for i in LOG_FEATURES]


def load_interest_config(path):
    config = load_json(path)
    model, train = config["model"], config["training"]
    sizes = [config[key] for key in ("candidate_budget", "folds", "history_length", "content_width")]
    sizes += [model["width"], model["hidden"], train["epochs"], train["batch_size"]]
    if (any(type(size) is not int or size < 1 for size in sizes) or type(config["seed"]) is not int
            or config["folds"] < 2 or config["candidate_budget"] < 2 or config["history_length"] != 5
            or config["content_width"] > 512 or not 0 <= model["dropout"] < 1
            or not math.isfinite(train["learning_rate"]) or train["learning_rate"] <= 0):
        raise ValueError("Invalid V2 ranking configuration")
    return config


def ranking_inputs(rows, clip, behavior, length):
    candidates = np.array([[clip.item_rows[item] for item in row["candidates"]] for row in rows], dtype=np.int32)
    histories = np.full((len(rows), length), -1, dtype=np.int32)
    for index, row in enumerate(rows):
        history = [clip.item_rows[item] for item in row["history"]]
        histories[index, length - len(history):] = history
    features = np.stack([rank_features(row, clip, behavior) for row in rows])
    features[:, :, LOG_FEATURES] = np.log1p(features[:, :, LOG_FEATURES])
    return histories, candidates, features


def four_route_training_folds(dataset, config, observations, queries, clip, k, towers, *, tower_quota=0):
    catalog, root = towers
    full = load_feature_tower(dataset, catalog, root, None)
    tower_config = full.training["config"]
    if any(tower_config[key] != config[key] for key in ("seed", "folds", "history_length")):
        raise ValueError("Four-route training and tower user folds or history length differ")
    settings = tower_config["retrieval"]

    def records(group, behavior, tower):
        eligible = [item for item in behavior.fallback if behavior.frequency[item]]
        scores = tower.retrieve((seq.history for seq, _ in group), k)
        for (seq, content), route in zip(group, scores, strict=True):
            routes = {"clip": content, "covisit": behavior.retrieve(seq.history, "covisit", k),
                      "transition": behavior.retrieve(seq.history, "transition", k), "two_tower": route}
            items, fused, filtered, ranks, _ = merge_routes(seq.history, routes, clip.item_rows, eligible, k,
                                                              settings["weights"], settings["rrf_constant"],
                                                              tower_quota=tower_quota)
            if len(items) != k:
                raise ValueError(f"Four-route training pool is shorter than {k} for {seq.user}")
            yield candidate_record(seq, items, fused) | {"route_scores": align_routes(filtered, items),
                                                          "route_ranks": align_routes(ranks, items)}

    for fold, behavior, fit_users, group in ranking_folds(observations, queries, config["folds"], config["seed"],
                                                           clip.item_rows.keys()):
        tower = load_feature_tower(dataset, catalog, root, fold)
        if tower.training["config"] != tower_config or tower.training["n_train_users"] != fit_users:
            raise ValueError(f"Retrieval tower and behavior fit users differ for fold {fold}")
        yield fold, behavior, fit_users, records(group, behavior, tower), tower_fingerprint(tower)


def prepare_interest_training(dataset, cache, clip_manifest, output, config, *, retrieval_towers=None, tower_quota=0):
    validate_tower_quota(tower_quota, config["candidate_budget"])
    if tower_quota and retrieval_towers is None:
        raise ValueError("The quota training pool requires out-of-fold retrieval towers")
    with new_directory(output) as stage:
        start = perf_counter()
        observations, queries, k, clip, source, clip_hash = ranker_training_inputs(
            dataset, cache, clip_manifest, config["candidate_budget"])
        stats, batches = [], []
        if retrieval_towers is None:
            groups = ((*group, None) for group in candidate_folds(observations, queries, k, config["folds"],
                                                                  config["seed"], clip.item_rows.keys()))
        else:
            groups = four_route_training_folds(dataset, config, observations, queries, clip, k,
                                                (TowerCatalog.load(dataset, cache), retrieval_towers),
                                                tower_quota=tower_quota)
        for fold, behavior, fit_users, rows, tower in groups:
            total, selected = 0, []
            for row in rows:
                total += 1
                if row["target_rank"] is not None:
                    selected.append(row)
            if selected:
                # Identifiers accompany every group so a user can audit the fold assignment.
                history, items, features = ranking_inputs(selected, clip, behavior, config["history_length"])
                targets = np.asarray([row["target_rank"] - 1 for row in selected], dtype=np.int32)
                users = np.asarray([row["user"] for row in selected])
                batches.append((history, items, features, targets, users, np.full(len(users), fold, dtype=np.int16)))
            stats.append({"fold": fold, "behavior_fit_users": fit_users, "queries": total,
                          "queries_with_positive": len(selected), **({"retrieval_tower": tower} if tower else {})})
            print(f"Ranking fold {fold}/{config['folds']}: {len(selected)}/{total} natural hits", flush=True)
        if not batches:
            raise ValueError("No cross-fitted candidate group has a natural positive")
        names = ("history", "candidates", "features", "targets", "users", "fold")
        arrays = {name: np.concatenate(parts) for name, parts in zip(names, zip(*batches, strict=True), strict=True)}
        data = stage / "groups.npz"
        np.savez(data, **arrays)
        save_json(stage / "groups.json", {
            "schema_version": SCHEMA, "dataset": dataset, "split": "train", "k": k,
            "n_train_users": len(observations), "n_queries": len(queries), "n_groups": len(arrays["targets"]),
            "retriever": "hybrid-two-tower" if retrieval_towers is not None else "hybrid",
            **({"tower_quota": tower_quota} if tower_quota else {}),
            "folds": stats, "seed": config["seed"], "history_length": config["history_length"],
            "features": list(FEATURES), "log1p_features": LOG_FEATURE_NAMES,
            "source_sha256": source, "training_clip_manifest_sha256": clip_hash, "sha256": sha256(data),
            "seconds": perf_counter() - start,
        }, meta=True)


def source_hashes(dataset, clip):
    return {"train.tsv": sha256(dataset_dir(dataset) / "train.tsv"), **clip.hashes}


def load_groups(dataset, directory, config, clip):
    meta = load_json(directory / "groups.json")
    path = directory / "groups.npz"
    if (meta["schema_version"] != SCHEMA or meta["dataset"] != dataset or meta["split"] != "train"
            or meta["k"] != config["candidate_budget"] or meta["history_length"] != config["history_length"]
            or meta["seed"] != config["seed"] or len(meta["folds"]) != config["folds"]
            or meta["features"] != list(FEATURES) or meta["log1p_features"] != LOG_FEATURE_NAMES
            or meta["source_sha256"] != source_hashes(dataset, clip)
            or meta["sha256"] != sha256(path)):
        raise ValueError("Training groups do not match the ranking configuration, CLIP cache or training split")
    with np.load(path, allow_pickle=False) as arrays:
        return meta, dict(arrays)


def load_feature_tower(dataset, catalog, root, fold):
    directory = root / ("full" if fold is None else str(fold))
    tower = TowerSearch(dataset, catalog, directory / "checkpoint", directory / "index")
    if tower.training.get("holdout_fold") != fold:
        raise ValueError(f"Unexpected holdout fold in ranking tower {directory}")
    return tower


def tower_fingerprint(tower):
    return {"model_sha256": tower.model_hash, "index_sha256": tower.index_hash}


def add_tower_features(tower, history, candidates, features):
    scores = tower.score_candidates(torch.from_numpy(history).long(), torch.from_numpy(candidates).long())
    present = np.isfinite(scores)
    count = present.sum(axis=1, keepdims=True).clip(min=1)
    mean = np.nansum(scores, axis=1, keepdims=True) / count
    centered = scores - mean
    std = np.sqrt(np.nansum(centered ** 2, axis=1, keepdims=True) / count).clip(min=1e-6)
    order = np.lexsort((candidates, np.where(present, -scores, np.inf)), axis=1)
    ranks = np.argsort(order, axis=1) / (count - 1).clip(min=1)
    extra = np.stack((centered / std, np.where(present, ranks, np.nan)), axis=-1).astype(np.float32)
    return np.concatenate((features, extra), axis=-1)


def fit_tower_features(dataset, cache, root, config, meta, groups, batch_size):
    catalog = TowerCatalog.load(dataset, cache)
    full = load_feature_tower(dataset, catalog, root, None)
    tower_config = full.training["config"]
    if (any(tower_config[field] != config[field] for field in ("seed", "folds", "history_length"))
            or full.training["n_train_users"] != meta["n_train_users"]):
        raise ValueError("Ranking and tower user folds or history length differ")
    base = groups["features"]
    features = np.empty((*base.shape[:2], base.shape[-1] + len(TOWER_FEATURES)), dtype=np.float32)
    fold_versions = {}
    for stats in meta["folds"]:
        fold = stats["fold"]
        tower = load_feature_tower(dataset, catalog, root, fold)
        if tower.training["config"] != tower_config or tower.training["n_train_users"] != stats["behavior_fit_users"]:
            raise ValueError(f"Tower and behavior fit users differ for fold {fold}")
        fold_versions[str(fold)] = tower_fingerprint(tower)
        selected = np.flatnonzero(groups["fold"] == fold)
        for start in range(0, len(selected), batch_size):
            batch = selected[start:start + batch_size]
            features[batch] = add_tower_features(tower, groups["history"][batch], groups["candidates"][batch], base[batch])
    return features, {"full": tower_fingerprint(full), "folds": fold_versions}


def content_table(clip, width):
    vectors = item_vectors(clip.text, clip.images, "fusion")
    vectors -= vectors.mean(axis=0)
    _, axes = np.linalg.eigh(vectors.T @ vectors)
    return normalize(vectors @ axes[:, -width:]).astype(np.float32)


def fit_interest_ranker(dataset, cache, training, output, config, *, threads, objective, towers=None,
                        semantic_cache=None, cover_channels="both"):
    if cover_channels not in ("both", "none", *COVER_CHANNELS) or (semantic_cache is None and cover_channels != "both"):
        raise ValueError("Selecting cover channels requires a semantic cache")
    torch.set_num_threads(threads)
    start = perf_counter()
    clip = ClipFeatures.from_cache(cache)
    meta, data = load_groups(dataset, training, config, clip)
    features, versions = data["features"], None
    train = config["training"]
    if towers is not None:
        features, versions = fit_tower_features(dataset, cache, towers, config, meta, data, train["batch_size"])
    cover_vectors, cover_meta = None, None
    if semantic_cache is not None:
        cover_vectors, cover_meta = load_cover_features(semantic_cache, dataset, clip)
        active = [channel for channel in COVER_CHANNELS if cover_channels in ("both", channel)]
        for index, channel in enumerate(COVER_CHANNELS):
            if channel not in active:
                cover_vectors[index] = 0
        cover_meta["active_channels"] = active
        base_width = features.shape[-1]
        combined = np.empty((*features.shape[:2], base_width + len(COVER_FEATURES)), dtype=np.float32)
        combined[..., :base_width] = features
        for start_index in range(0, len(features), train["batch_size"]):
            batch = slice(start_index, start_index + train["batch_size"])
            combined[batch, :, base_width:] = cover_similarities(cover_vectors, data["history"][batch],
                                                                 data["candidates"][batch])
        features = combined

    # Fit feature scaling on OOF groups only. An entirely missing feature has neutral scaling.
    present = np.isfinite(features)
    counts = present.sum(axis=(0, 1)).clip(min=1)
    mean = (np.nansum(features, axis=(0, 1), dtype=np.float64) / counts).astype(np.float32)
    variance = np.nansum((features - mean) ** 2, axis=(0, 1), dtype=np.float64) / counts
    std = np.sqrt(variance).clip(min=1e-6).astype(np.float32)
    table = content_table(clip, config["content_width"])
    fixed = {name: torch.from_numpy(value) for name, value in {"item_features": table, "mean": mean, "std": std}.items()}
    torch.manual_seed(config["seed"])
    model = InterestRanker(**fixed, **config["model"], history_length=config["history_length"])
    optimizer = torch.optim.AdamW(model.parameters(), lr=train["learning_rate"])
    history, candidates, targets = (torch.from_numpy(data[key]).long() for key in ("history", "candidates", "targets"))
    features = torch.from_numpy(features)
    losses = []
    with new_directory(output) as stage:
        for epoch in range(train["epochs"]):
            total = 0.0
            for batch in torch.randperm(len(targets)).split(train["batch_size"]):
                loss = ranking_loss(model(history[batch], candidates[batch], features[batch]), targets[batch], objective)
                optimizer.zero_grad(set_to_none=True)
                loss.backward()
                torch.nn.utils.clip_grad_norm_(model.parameters(), 5.0, error_if_nonfinite=True)
                optimizer.step()
                total += float(loss.detach()) * len(batch)
            losses.append(total / len(targets))
            print(f"Interest ranker {objective} epoch {epoch + 1}/{train['epochs']}: loss={losses[-1]:.5f}", flush=True)
        model_path = stage / "interest_ranker.pt"
        checkpoint = {"state": model.state_dict(), **fixed}
        if cover_vectors is not None:
            checkpoint["cover_vectors"] = torch.from_numpy(cover_vectors)
        torch.save(checkpoint, model_path)
        save_json(stage / "interest_ranker.json", {
            "schema_version": SCHEMA, "dataset": dataset, "objective": objective, "config": config,
            "features": list(FEATURES) + (list(TOWER_FEATURES) if versions else [])
            + (list(COVER_FEATURES) if cover_meta else []), "log1p_features": meta["log1p_features"],
            **({"cover_features": cover_meta} if cover_meta else {}),
            "source_sha256": meta["source_sha256"], "training_groups_sha256": meta["sha256"],
            "training_clip_manifest_sha256": meta["training_clip_manifest_sha256"],
            "n_training_groups": len(targets), "n_behavior_train_users": meta["n_train_users"], "tower": versions,
            "training_retriever": meta.get("retriever", "hybrid"),
            **({"training_tower_quota": meta["tower_quota"]} if meta.get("tower_quota") else {}),
            "model_sha256": sha256(model_path), "loss": losses, "threads": threads, "seconds": perf_counter() - start,
        }, meta=True)


class InterestScorer:
    def __init__(self, dataset, cache, clip, ranker, towers=None, *, catalog=None):
        path = ranker / "interest_ranker.pt"
        self.training = load_json(ranker / "interest_ranker.json")
        training = self.training
        config = training["config"]
        self.clip = clip
        self.length, self.k = config["history_length"], config["candidate_budget"]
        names = list(FEATURES) + (list(TOWER_FEATURES) if towers is not None else [])
        if training.get("cover_features") is not None:
            names.extend(COVER_FEATURES)
        if (training["schema_version"] != SCHEMA or training["dataset"] != dataset or training["features"] != names
                or training["log1p_features"] != LOG_FEATURE_NAMES or training["source_sha256"] != source_hashes(dataset, clip)
                or training["model_sha256"] != sha256(path)):
            raise ValueError("Interest ranker does not match the training split, feature cache or tower option")
        self.tower = None
        if towers is not None:
            self.tower = load_feature_tower(dataset, catalog or TowerCatalog.load(dataset, cache), towers, None)
            if tower_fingerprint(self.tower) != training["tower"]["full"]:
                raise ValueError("Full-data tower differs from the ranking checkpoint metadata")
        fixed = torch.load(path, map_location="cpu", weights_only=True)
        state = fixed.pop("state")
        stored = fixed.pop("cover_vectors", None)
        self.cover_vectors = None
        if training.get("cover_features") is not None:
            if stored is None or training["cover_features"]["item_ids_sha256"] != clip.hashes["item_ids.npy"]:
                raise ValueError("Cover feature checkpoint does not match the scoring catalog")
            self.cover_vectors = stored.numpy()
            validate_vectors(self.cover_vectors, len(clip.item_rows))
        self.model = InterestRanker(**fixed, **config["model"], history_length=self.length).eval()
        self.model.load_state_dict(state)

    @torch.inference_mode()
    def score(self, rows, behavior):
        # Group short pools by width without changing row or candidate order.
        groups = {}
        scores = [[] for _ in rows]
        for index, row in enumerate(rows):
            if row["candidates"]:
                groups.setdefault(len(row["candidates"]), []).append(index)
        for group in groups.values():
            history, items, features = ranking_inputs([rows[i] for i in group], self.clip, behavior, self.length)
            if self.tower:
                features = add_tower_features(self.tower, history, items, features)
            if self.cover_vectors is not None:
                features = np.concatenate((features, cover_similarities(self.cover_vectors, history, items)), axis=-1)
            logits = self.model(torch.from_numpy(history).long(), torch.from_numpy(items).long(), torch.from_numpy(features))
            for index, predictions in zip(group, logits.numpy(), strict=True):
                scores[index] = predictions
        return [rerank_record(row, predictions) for row, predictions in zip(rows, scores, strict=True)]


def rank_interest_manifest(dataset, cache, manifest, ranker, output, *, benchmark_users, batch_size, threads, towers=None):
    torch.set_num_threads(threads)
    clip = ClipFeatures.from_cache(cache)
    scorer = InterestScorer(dataset, cache, clip, ranker, towers)
    training, k = scorer.training, scorer.k
    hashes = training["source_sha256"]
    meta = verified_sidecar(manifest, "manifest_sha256")
    split, sources = meta["split"], meta["source_sha256"]
    v2 = meta["method"] in V2_METHODS
    if (meta["dataset"] != dataset or split not in ("val", "test")
            or not (meta["method"] == "hybrid" or v2) or meta["k"] != k
            or meta["n_behavior_train_users"] != training["n_behavior_train_users"]
            or meta["behavior_train_manifest_sha256"] is not None
            or any(sources.get(key) != value for key, value in hashes.items())
            or sources.get(f"{split}.tsv") != sha256(dataset_dir(dataset) / f"{split}.tsv")):
        raise ValueError("Interest ranking requires a matching natural hybrid evaluation manifest")
    rows = list(natural_rows(read_jsonl(manifest), allow_empty_candidates=v2).values())
    queries = {seq.user: (seq.history, seq.target) for seq in load_sequences(dataset, split)}
    minimum = 0 if v2 else k
    if len(rows) != meta["n_users"] or any(not minimum <= len(row["candidates"]) <= k or
                                            queries.get(row["user"]) != (row["history"], row["target"]) for row in rows):
        raise ValueError("Candidate rows do not match the recorded budget or evaluation users")
    observations = dict(read_interactions(dataset, "train"))
    if any(row["user"] in observations for row in rows):
        raise ValueError("Interest ranking requires disjoint training and evaluation users")
    behavior = BehaviorIndex(observations.values(), clip.item_rows.keys())
    def score(batch):
        return scorer.score(batch, behavior)

    with new_directory(output) as stage:
        start = perf_counter()
        path = stage / "scores.jsonl"
        save_jsonl(path, (row for offset in range(0, len(rows), batch_size) for row in score(rows[offset:offset + batch_size])))
        batch_seconds = perf_counter() - start
        latency = None
        if benchmark_users:
            for row in rows[:5]:
                score([row])
            sample = np.linspace(0, len(rows) - 1, min(benchmark_users, len(rows)), dtype=int)
            times = []
            for index in sample:
                start = perf_counter()
                score([rows[index]])
                times.append(perf_counter() - start)
            latency = latency_summary(times) | {"n_users": len(times), "warmup": min(5, len(rows)), "threads": threads}
        save_json(stage / "scores.meta.json", {
            "dataset": dataset, "split": split, "n_users": len(rows), "k": k, "training_k": k,
            "candidate_sha256": meta["manifest_sha256"], "model_sha256": training["model_sha256"],
            "tower": training["tower"]["full"] if scorer.tower else None, "sha256": sha256(path),
            "retrieval_tower_sha256": meta.get("tower_model_sha256"),
            **({"tower_quota": meta["tower_quota"]} if meta.get("tower_quota") else {}),
            "ranker_cpu_latency": latency, "batch_seconds": batch_seconds, "objective": training["objective"],
        }, meta=True)
