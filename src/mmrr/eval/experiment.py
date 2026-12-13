"""Evaluation against a complete natural manifest, including unscored misses."""
from __future__ import annotations

import math
from collections import Counter, defaultdict

import numpy as np

from mmrr.data.schema import Sequence
from mmrr.eval.ranking import candidate_record, rank_of, sort_by_score

RANK_METRICS = ("HR@3", "HR@10", "NDCG@3", "NDCG@10")


def _index(rows, *, allow_empty=False):
    users = {}
    for row in rows:
        if row["user"] in users:
            raise ValueError(f"Duplicate user: {row['user']}")
        users[row["user"]] = row
    if not users and not allow_empty:
        raise ValueError("Empty ranking file")
    return users


def natural_rows(manifest, *, allow_empty_candidates=False):
    users = _index(manifest)
    for row in users.values():
        items = row["candidates"]
        if (row.get("oracle_injected") or not (items or allow_empty_candidates) or len(set(items)) != len(items)
                or set(items).intersection(row["history"])
                or row["target_rank"] != rank_of(items, row["target"])):
            raise ValueError(f"Invalid natural candidate manifest for {row['user']}")
    return users


def match_scores(users, scored):
    """Check membership and ensure all natural hits have scores."""
    indexed = _index(scored, allow_empty=True)
    if indexed.keys() - users.keys():
        raise ValueError("Scores contain users outside the manifest")
    for user, row in users.items():
        result = indexed.get(user)
        if result is None:
            if row["target_rank"] is not None:
                raise ValueError(f"Missing scores for a natural hit: {user}")
            continue
        items = row["candidates"]
        if (result["candidates"] != items or result["target"] != row["target"]
                or len(result["scores"]) != len(items) or not all(map(math.isfinite, result["scores"]))
                or set(result["reranked"]) != set(items) or len(result["reranked"]) != len(items)):
            raise ValueError(f"Scores do not match the natural candidates for {user}")
    return indexed


def ranked_shortlist(manifest, scored, k):
    users = natural_rows(manifest)
    results = match_scores(users, scored)
    if len(results) != len(users):
        raise ValueError("Exporting re-ranked candidates requires scores for every user")
    if k < 1 or any(k > len(row["candidates"]) for row in users.values()):
        raise ValueError("Shortlist cutoff exceeds the candidate budget")
    for user, row in users.items():
        result = results[user]
        selected = result["reranked"][:k]
        scores = dict(zip(result["candidates"], result["scores"], strict=True))
        yield candidate_record(Sequence(user, row["history"], row["target"]),
                               selected, [scores[item] for item in selected])


def _metric(rank, name):
    value, cutoff = name.split("@")
    if rank is None or rank > int(cutoff):
        return 0.0
    return 1.0 if value == "HR" else 1.0 / math.log2(rank + 1)


def summarize_ranks(ranks):
    return {name: sum(_metric(rank, name) for rank in ranks) / len(ranks) if ranks else None
            for name in RANK_METRICS}


def evaluate_natural(manifest, scored=None, *, k=None, n_items=None, popularity=None, content_reference=None,
                     candidate_budget=None):
    users = natural_rows(manifest, allow_empty_candidates=candidate_budget is not None)
    results = match_scores(users, scored) if scored is not None else {}
    per_user = []
    coverage = set()
    by_history = defaultdict(list)
    by_content = defaultdict(list)
    by_frequency = defaultdict(list)
    reference = natural_rows(content_reference) if content_reference is not None else None
    if reference is not None and reference.keys() != users.keys():
        raise ValueError("Content reference and evaluated manifest have different users")
    budgets = {len(row["candidates"]) for row in users.values()}
    if candidate_budget is None and len(budgets) != 1:
        raise ValueError("Use a consistent candidate budget")
    budget = candidate_budget if candidate_budget is not None else next(iter(budgets))
    k = budget if k is None else k
    if max(budgets) > budget or not 1 <= k <= budget:
        raise ValueError("Use a consistent candidate budget")
    rescued_group = "variant_only" if candidate_budget is not None else "behavior_rescued"
    for user, row in users.items():
        items = row["candidates"][:k]
        coverage.update(items)
        original_rank = rank_of(items, row["target"])
        ranked = results[user]["reranked"] if user in results else items
        selected = set(items)
        rank = rank_of([item for item in ranked if item in selected], row["target"])
        per_user.append({"user": user, "target": row["target"], "retrieval_rank": original_rank,
                         "rank": rank})
        by_history[len(row["history"])].append(per_user[-1])
        if reference is not None:
            base = reference[user]
            if (base["target"], base["history"]) != (row["target"], row["history"]):
                raise ValueError("Mismatched content reference target or history")
            group = ("content_recalled" if base["target_rank"] is not None else
                     rescued_group if original_rank is not None else "missed_by_both")
            by_content[group].append(rank)
    hits = [row for row in per_user if row["retrieval_rank"] is not None]
    cutoffs = sorted({10, 20, 50, 100, 200, 400, k})
    summary = {
        "n_users": len(per_user), "n_scored": len(results), "n_hits": len(hits), "k": k,
        "candidate_recall": len(hits) / len(per_user), "catalog_items_retrieved": len(coverage),
        "catalog_coverage": len(coverage) / n_items if n_items else None,
        "retrieval": summarize_ranks([row["retrieval_rank"] for row in per_user]),
        "conditional_retrieval": summarize_ranks([row["retrieval_rank"] for row in hits]),
        "ranking": summarize_ranks([row["rank"] for row in per_user]),
        "conditional_ranking": summarize_ranks([row["rank"] for row in hits]),
        "recall": {f"Recall@{cutoff}": sum(_metric(row["retrieval_rank"], f"HR@{cutoff}")
                                         for row in per_user) / len(per_user)
                   for cutoff in cutoffs if cutoff <= k},
        "ranking_hit_rates": {f"HR@{cutoff}": sum(_metric(row["rank"], f"HR@{cutoff}")
                                                  for row in per_user) / len(per_user)
                              for cutoff in cutoffs if cutoff <= k},
        "metrics_by_history_length": {
            str(length): {"n_users": len(group),
                          "candidate_recall": sum(row["retrieval_rank"] is not None for row in group) / len(group),
                          **summarize_ranks([row["rank"] for row in group])}
            for length, group in sorted(by_history.items())
        },
    }
    if popularity is not None:
        buckets = Counter()
        bucket_hits = Counter()
        for row in per_user:
            count = popularity.get(row["target"], 0)
            bucket = "0" if count == 0 else "1-10" if count <= 10 else "11-100" if count <= 100 else "101+"
            buckets[bucket] += 1
            bucket_hits[bucket] += row["retrieval_rank"] is not None
            by_frequency[bucket].append(row["rank"])
        summary["recall_by_train_frequency"] = {
            bucket: {"n_users": n, "hits": bucket_hits[bucket], "recall": bucket_hits[bucket] / n}
            for bucket, n in sorted(buckets.items())
        }
        summary["metrics_by_train_frequency"] = {bucket: {"n_users": len(ranks), **summarize_ranks(ranks)}
                                                 for bucket, ranks in sorted(by_frequency.items())}
    if reference is not None:
        summary["metrics_by_content_recall"] = {group: {"n_users": len(ranks), **summarize_ranks(ranks)}
                                               for group, ranks in sorted(by_content.items())}
    return summary, per_user


def fused_runs(manifest, scored, weight):
    """Combine rank percentiles, preserving archived Qwen and CLIP endpoints."""
    if not math.isfinite(weight) or not 0 <= weight <= 1:
        raise ValueError("Fusion weight must be in [0, 1]")
    users = natural_rows(manifest)
    results = match_scores(users, scored)
    for user, result in results.items():
        items = users[user]["candidates"]
        qwen_position = {i: pos for pos, i in enumerate(result["reranked"])}
        scale = max(1, len(items) - 1)
        scores = [1 - ((1 - weight) * pos + weight * qwen_position[item]) / scale
                  for pos, item in enumerate(items)]
        ranked, _ = sort_by_score(items, scores)
        yield {**result, "scores": scores, "reranked": ranked,
               "target_rank_rerank": rank_of(ranked, result["target"])}


def paired_bootstrap(baseline, variant, *, samples=2000, seed=2025, retrieval_k=None, ranking_k=None):
    before, after = _index(baseline), _index(variant)
    if before.keys() != after.keys() or samples < 1:
        raise ValueError("Both runs must have the same users and a positive bootstrap budget")
    if any(before[user]["target"] != after[user]["target"] for user in before):
        raise ValueError("Mismatched evaluation targets")
    if retrieval_k is None and any(before[user]["retrieval_rank"] != after[user]["retrieval_rank"] for user in before):
        raise ValueError("Mismatched retrieval ranks")
    metric_names = list(RANK_METRICS)
    if ranking_k is not None and f"HR@{ranking_k}" not in metric_names:
        metric_names.append(f"HR@{ranking_k}")
    delta = [[_metric(after[user]["rank"], name) - _metric(before[user]["rank"], name)
              for user in before] for name in metric_names]
    if retrieval_k is not None:
        metric_names.append(f"Recall@{retrieval_k}")
        hit_metric = f"HR@{retrieval_k}"
        delta.append([_metric(after[user]["retrieval_rank"], hit_metric)
                      - _metric(before[user]["retrieval_rank"], hit_metric) for user in before])
    delta = np.asarray(delta, dtype=np.float64).T
    rng = np.random.default_rng(seed)
    draws = []
    for start in range(0, samples, 64):
        indexes = rng.integers(0, len(delta), (min(64, samples - start), len(delta)))
        draws.append(delta[indexes].mean(axis=1))
    low, high = np.quantile(np.concatenate(draws), [0.025, 0.975], axis=0)
    return {name: {"difference": float(mean), "ci95": [float(a), float(b)]}
            for name, mean, a, b in zip(metric_names, delta.mean(axis=0), low, high, strict=True)}


def ranking_movement(baseline, variant, k, *, depth):
    """Break down promoted and retained top-k hits on an already matched candidate set."""
    after = {row["user"]: row for row in variant}
    cohorts = defaultdict(Counter)
    for row in baseline:
        original = row["retrieval_rank"]
        if original is None:
            continue
        before_hit = row["rank"] is not None and row["rank"] <= k
        final = after[row["user"]]["rank"]
        after_hit = final is not None and final <= k
        selected = ["all_recalled"]
        if depth > 100:
            selected.append("retrieval_1_100" if original <= 100 else "retrieval_101_plus")
        for name in selected:
            counts = cohorts[name]
            counts["n_recalled"] += 1
            counts["baseline_hits"] += before_hit
            counts["variant_hits"] += after_hit
            counts["retained"] += before_hit and after_hit
            counts["promoted"] += not before_hit and after_hit
    return {"k": k, "cohorts": {
        name: dict(c) | {"lost": c["baseline_hits"] - c["retained"],
                         "retention_rate": c["retained"] / c["baseline_hits"] if c["baseline_hits"] else None,
                         "promotion_rate": c["promoted"] / (c["n_recalled"] - c["baseline_hits"])
                         if c["n_recalled"] > c["baseline_hits"] else None}
        for name, c in sorted(cohorts.items())}}


def retrieval_movement(baseline, variant, k):
    """Attribute top-k changes to newly recalled, dropped, and shared targets."""
    after = _index(variant)
    groups = {name: Counter(n_users=0, baseline_hits=0, variant_hits=0, retained=0)
              for name in ("newly_recalled", "dropped", "shared", "missed_by_both")}
    names = {(False, True): "newly_recalled", (True, False): "dropped", (True, True): "shared",
             (False, False): "missed_by_both"}
    for row in baseline:
        current = after[row["user"]]
        recall = (row["retrieval_rank"] is not None, current["retrieval_rank"] is not None)
        left, right = (item["rank"] is not None and item["rank"] <= k for item in (row, current))
        counts = groups[names[recall]]
        counts["n_users"] += 1
        counts["baseline_hits"] += left
        counts["variant_hits"] += right
        counts["retained"] += left and right
    before_hits = sum(counts["baseline_hits"] for counts in groups.values())
    retained = sum(counts["retained"] for counts in groups.values())
    return {"k": k, "cohorts": dict(groups), "retained_baseline_hits": retained,
            "baseline_retention_rate": retained / before_hits if before_hits else None}
