"""Stable top-K assembly and optional near-duplicate demotion."""
from __future__ import annotations

from dataclasses import dataclass

import numpy as np

from mmrr.artifacts import new_directory, save_json, save_jsonl, sha256, verified_sidecar
from mmrr.eval.experiment import match_scores, natural_rows
from mmrr.eval.ranking import rerank_record
from mmrr.io import read_jsonl
from mmrr.retrieval import item_vectors


@dataclass(frozen=True)
class Slate:
    order: list[int]
    changes: list[dict]


class SlatePolicy:
    def __init__(self, catalog, threshold=None, window=50):
        if window < 1 or threshold is not None and not 0 <= threshold <= 1:
            raise ValueError("Use a positive slate window and a similarity threshold in [0, 1]")
        self.lookup = {item: row for row, item in enumerate(catalog.ids.tolist())}
        self.present = catalog.mask.any(axis=1)
        self.vectors = item_vectors(catalog.text * catalog.mask[:, :1], catalog.cover * catalog.mask[:, 1:], "fusion")
        self.threshold, self.window = threshold, window

    def build(self, ranked, k):
        if k < 1 or self.threshold is not None and k > self.window:
            raise ValueError("Slate size must be positive and fit the enabled slate window")
        ordered, original, changes = [], {}, []
        for position, item in enumerate(ranked, 1):
            if item in original:
                changes.append({"item_id": item, "from": position, "to": None, "reason": "duplicate_id"})
            else:
                original[item] = position
                ordered.append(item)
        if self.threshold is None:
            return Slate(ordered, changes)

        accepted, accepted_rows, deferred = [], [], {}
        for item in ordered[:self.window]:
            if len(accepted) == k:
                break
            row = self.lookup[item]
            if self.present[row] and accepted_rows:
                similarities = self.vectors[accepted_rows] @ self.vectors[row]
                closest = int(similarities.argmax())
                if similarities[closest] >= self.threshold:
                    deferred[item] = float(similarities[closest])
                    continue
            accepted.append(item)
            if self.present[row]:
                accepted_rows.append(row)
        fill = list(deferred)[:max(0, k - len(accepted))]
        head = accepted + fill
        selected = set(head)
        final = head + [item for item in ordered if item not in selected]
        for position, item in enumerate(final, 1):
            if item in deferred or position <= k and position != original[item]:
                reason = ("near_duplicate_backfill" if item in fill else "near_duplicate" if item in deferred
                          else "promoted_for_diversity")
                record = {"item_id": item, "from": original[item], "to": position, "reason": reason}
                if item in deferred:
                    record["cosine"] = round(deferred[item], 6)
                changes.append(record)
        return Slate(final, changes)

    def mean_similarity(self, items):
        rows = [self.lookup[item] for item in items if self.present[self.lookup[item]]]
        if len(rows) < 2:
            return None
        vectors = self.vectors[rows]
        return float((vectors @ vectors.T)[np.triu_indices(len(rows), 1)].mean())


def export_slates(dataset, cache, manifest, scores, output, *, k, threshold, window):
    from mmrr.prepare import CLIP_ARRAYS
    from mmrr.tower import TowerCatalog

    source = verified_sidecar(manifest, "manifest_sha256")
    input_scores = verified_sidecar(scores)
    if (source["dataset"] != dataset or source["manifest_sha256"] != input_scores["candidate_sha256"]
            or k > source["k"]):
        raise ValueError("Slate inputs must use the same candidate manifest and a slate within its budget")
    catalog = TowerCatalog.load(dataset, cache)
    if any(source["source_sha256"].get(f"{name}.npy") != catalog.hashes[f"{name}.npy"] for name in CLIP_ARRAYS):
        raise ValueError("Slate cache does not match the candidate manifest")
    candidates = natural_rows(read_jsonl(manifest), allow_empty_candidates=True)
    ranked = match_scores(candidates, read_jsonl(scores))
    if ranked.keys() != candidates.keys():
        raise ValueError("Slate evaluation requires scores for every query")
    policy = SlatePolicy(catalog, threshold, window)
    before_items, after_items, before_ils, after_ils = set(), set(), [], []
    changed = 0

    def records():
        nonlocal changed
        for user, row in candidates.items():
            original = ranked[user]["reranked"]
            result = policy.build(original, k)
            before, after = original[:k], result.order[:k]
            changed += before != after
            before_items.update(before)
            after_items.update(after)
            before_ils.append(policy.mean_similarity(before))
            after_ils.append(policy.mean_similarity(after))
            rank = {item: index for index, item in enumerate(result.order, 1)}
            yield rerank_record(row, [1 / rank[item] for item in row["candidates"]]) | {"slate_changes": result.changes}

    def list_metrics(items, similarities):
        valid = [score for score in similarities if score is not None]
        return {"unique_items": len(items), "catalog_coverage": len(items) / len(catalog.ids),
                "mean_pairwise_cosine": float(np.mean(valid)) if valid else None, "n_similarity_slates": len(valid)}

    with new_directory(output) as stage:
        path = stage / "scores.jsonl"
        count = save_jsonl(path, records())
        save_json(stage / "scores.meta.json", {
            "dataset": dataset, "split": source["split"], "n_users": count, "k": source["k"], "slate_size": k,
            "candidate_sha256": source["manifest_sha256"], "input_scores_sha256": input_scores["sha256"],
            "model_sha256": input_scores["model_sha256"], "sha256": sha256(path), "threshold": threshold,
            "window": window, "score_type": "inverse_slate_rank", "n_changed": changed,
            "before": list_metrics(before_items, before_ils), "after": list_metrics(after_items, after_ils),
        }, meta=True)
