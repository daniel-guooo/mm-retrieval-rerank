"""Chronological next-item prefixes and deterministic user-level folds."""
from __future__ import annotations

import random
from collections import Counter
from dataclasses import asdict, dataclass

from mmrr.artifacts import new_directory, save_json, save_jsonl, sha256
from mmrr.data.loaders import dataset_dir, read_interactions
from mmrr.data.schema import Sequence


def user_folds(users, count, seed):
    shuffled = sorted(users)
    if not 2 <= count <= len(shuffled):
        raise ValueError("The fold count must be between two and the number of training users")
    random.Random(seed).shuffle(shuffled)
    return [set(shuffled[index::count]) for index in range(count)]


@dataclass(frozen=True)
class TrainingPrefix(Sequence):
    query_id: str
    prefix_end: int
    fold: int


def training_prefixes(observations, folds, seed, history_length):
    if history_length < 1:
        raise ValueError("History length must be positive")
    if len({user for user, _ in observations}) != len(observations):
        raise ValueError("User IDs must be unique in a split")
    groups = user_folds((user for user, _ in observations), folds, seed)
    assignment = {user: fold for fold, users in enumerate(groups, 1) for user in users}
    for user, items in observations:
        for end in range(1, len(items)):
            yield TrainingPrefix(user, items[max(0, end - history_length):end], items[end],
                                 f"{user}__{end}", end, assignment[user])


def export_prefixes(dataset, output, *, folds, seed, history_length):
    observations = read_interactions(dataset, "train")
    prefixes = list(training_prefixes(observations, folds, seed, history_length))
    if not prefixes:
        raise ValueError("No training transitions")
    counts = Counter(p.fold for p in prefixes)
    with new_directory(output) as stage:
        manifest = stage / "prefixes.jsonl"
        save_jsonl(manifest, (asdict(prefix) for prefix in prefixes))
        save_json(stage / "prefixes.meta.json", {
            "schema_version": 1, "dataset": dataset, "split": "train", "seed": seed,
            "history_length": history_length, "n_queries": len(prefixes),
            "target_in_history": sum(p.target in p.history for p in prefixes),
            "folds": [{"fold": fold, "users": len(users), "queries": counts[fold]}
                      for fold, users in enumerate(user_folds(dict(observations), folds, seed), 1)],
            "source_sha256": {"train.tsv": sha256(dataset_dir(dataset) / "train.tsv")},
            "manifest_sha256": sha256(manifest),
        }, meta=True)
    return len(prefixes)
