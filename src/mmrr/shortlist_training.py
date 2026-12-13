"""Training-only nested cross-fitting for Qwen shortlist supervision."""
from __future__ import annotations

import random
from collections import Counter

from mmrr.artifacts import new_directory, save_json, save_jsonl, sha256
from mmrr.behavior import BehaviorIndex, behavior_candidate_record
from mmrr.eval.ranking import rank_of, sort_by_score
from mmrr.io import read_jsonl
from mmrr.ranker import cross_fitted_examples, fit_booster, rank_features, ranker_training_inputs, user_folds


def nested_shortlists(observations, queries, route_k, k, clip, *, folds, inner_folds, seed, rounds, threads):
    for fold, holdout in enumerate(user_folds(observations, folds, seed), 1):
        fit_observations = {user: seq for user, seq in observations.items() if user not in holdout}
        fit_queries = [(seq, clip_scores) for seq, clip_scores in queries if seq.user not in holdout]
        print(f"Training shortlist ranker {fold}/{folds}, holding out {len(holdout)} users", flush=True)
        x, y, groups, inner = cross_fitted_examples(fit_observations, fit_queries, route_k,
                                                  inner_folds, seed, clip)
        booster, _ = fit_booster(x, y, groups, seed=seed, rounds=rounds, threads=threads)
        del x, y, groups
        behavior = BehaviorIndex(fit_observations.values(), clip.item_rows.keys())
        for query, content in queries:
            if query.user not in holdout:
                continue
            row = behavior_candidate_record(query, behavior, "hybrid", route_k, content)
            ranked, scores = sort_by_score(row["candidates"],
                                           booster.predict(rank_features(row, clip, behavior), num_threads=1))
            ranked = ranked[:k]
            yield {"user": query.user, "history": query.history, "target": query.target,
                   "candidates": ranked, "target_rank": rank_of(ranked, query.target),
                   "scores": scores[:k], "fold": fold, "behavior_and_ranker_fit_users": len(fit_observations),
                   "ranker_supervised_users": sum(s["queries_with_positive"] for s in inner)}


def mixed_pairs(rows, observations, catalog, seed, stats):
    rng = random.Random(seed)
    for row in rows:
        stats["shortlists"] += 1
        if row["target_rank"] is None:
            continue
        stats["shortlists_with_positive"] += 1
        observed = set(observations[row["user"]])
        head = [item for item in row["candidates"][:10] if item not in observed]
        tail = [item for item in row["candidates"][10:] if item not in observed]
        if len(head) + len(tail) < 2:
            continue
        near = rng.choice(head) if head else rng.choice(tail)
        remaining = [item for item in (tail or head) if item != near]
        farther = rng.choice(remaining or [item for item in head + tail if item != near])
        excluded = observed | set(row["candidates"])
        if len(excluded) >= len(catalog):
            continue
        random_item = rng.choice(catalog)
        while random_item in excluded:
            random_item = rng.choice(catalog)
        stats["paired_users"] += 1
        for item, source in ((near, "shortlist_head"), (farther, "shortlist_tail"), (random_item, "random")):
            item_rank = rank_of(row["candidates"], item)
            actual_source = source if item_rank is None else ("shortlist_head" if item_rank <= 10 else "shortlist_tail")
            stats[actual_source] += 1
            yield {"user": row["user"], "history": row["history"], "positive_item": row["target"],
                   "negative_item": item, "negative_source": actual_source, "negative_rank": item_rank,
                   "fold": row["fold"]}


def prepare_shortlist_training(dataset, cache, clip_manifest, output, *, k, folds, inner_folds, seed, rounds, threads):
    with new_directory(output) as stage:
        observations, queries, route_k, clip, hashes, clip_hash = ranker_training_inputs(dataset, cache, clip_manifest)
        if not 3 <= k <= route_k:
            raise ValueError("The training shortlist must have between 3 and the original candidate count")
        shortlists = stage / "shortlists.jsonl"
        pairs = stage / "pairs.jsonl"
        save_jsonl(shortlists, nested_shortlists(observations, queries, route_k, k, clip,
                                               folds=folds, inner_folds=inner_folds, seed=seed,
                                               rounds=rounds, threads=threads))
        stats = Counter()
        n = save_jsonl(pairs, mixed_pairs(read_jsonl(shortlists), observations, sorted(clip.item_rows), seed, stats))
        if not n:
            raise ValueError("No natural shortlist supplied usable positive/negative training pairs")
        save_json(pairs.with_suffix(".meta.json"), {
            "dataset": dataset, "split": "train", "strategy": "shortlist_mixed", "format": "shortlist_pairs_v1",
            "train_sha256": hashes["train.tsv"], "sha256": sha256(pairs), "seed": seed, "n_examples": n,
            "clip_candidates_sha256": clip_hash, "shortlists_sha256": sha256(shortlists),
            "shortlist_k": k, "retrieval_k": route_k, "outer_folds": folds, "inner_folds": inner_folds,
            "lightgbm_rounds": rounds, "source_sha256": hashes, "counts": dict(stats),
        }, meta=True)
        print(f"Saved {n} pairs from {stats['paired_users']} users to {output}", flush=True)
