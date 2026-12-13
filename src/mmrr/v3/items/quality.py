"""v3-items-eval orchestration: every number in reports/v3/ws3-items.md comes from here."""
from __future__ import annotations

from pathlib import Path

import numpy as np

from mmrr.artifacts import save_json, save_jsonl
from mmrr.v3 import contracts
from mmrr.v3.config import config_hash
from mmrr.v3.eval import metrics
from mmrr.v3.items import evaluate
from mmrr.v3.items.store import ItemStore

MAIN_MODE = "max_last"
BASELINE = "fusion_clip"


def holdout(queries_dir: Path, name: str):
    frame = contracts.read_queries(queries_dir / f"{name}.parquet")
    return list(frame["query_id"]), list(frame["history"]), [int(t) for t in frame["target"]]


def fold_holdout(queries_dir: Path, fold: int):
    """Last position of each fold-k training user: these users are unseen by the fold-k version."""
    frame = contracts.read_queries(queries_dir / "train.parquet")
    frame = frame[frame["fold"] == fold]
    frame = frame.loc[frame.groupby("user")["prefix_end"].idxmax()].sort_values("query_id")
    return list(frame["query_id"]), list(frame["history"]), [int(t) for t in frame["target"]]


def knn_section(store: ItemStore, data: dict, vectors: list[str], ks, out_dir: Path):
    freq = store.train_freq()
    results, ranks_kept = {}, {}
    for split, (qids, histories, targets) in data.items():
        target_freq = [freq[store.index(t)] for t in targets]
        for name in vectors:
            V = store.vectors(name)
            for mode in evaluate.QUERY_MODES:
                ranks = evaluate.target_ranks(V, store.item_ids, histories, targets, mode)
                key = f"{name}/{split}/{mode}"
                results[key] = {**{f"Recall@{k}": evaluate.recall(ranks, k) for k in ks},
                                "HR@10": evaluate.recall(ranks, 10),
                                "buckets": evaluate.recall_by_bucket(ranks, target_freq, ks)}
                ranks_kept[key] = ranks
                if mode == MAIN_MODE:
                    save_jsonl(out_dir / "ranks" / f"{name}-{split}-{mode}.jsonl",
                               ({"query_id": q, "target": t, "rank": r} for q, t, r in zip(qids, targets, ranks)))
    bootstrap = {}
    for key, ranks in ranks_kept.items():
        name, split, mode = key.split("/")
        if name == BASELINE:
            continue
        base = ranks_kept[f"{BASELINE}/{split}/{mode}"]
        bootstrap[key] = {f"Recall@{k}": evaluate.paired_recall_bootstrap(base, ranks, k) for k in ks}
    return results, bootstrap, ranks_kept


def fold_section(store: ItemStore, queries_dir: Path, folds: int, ks, name: str = "aligned_v1"):
    """Cross-fit check: fold-k vectors on fold-k users (unseen) vs the full version (seen) and CLIP."""
    out = {}
    for fold in range(folds):
        qids, histories, targets = fold_holdout(queries_dir, fold)
        row = {"n": len(qids)}
        for label, V in (("fold", store.vectors(name, fold)), ("full_seen", store.vectors(name)),
                         (BASELINE, store.vectors(BASELINE))):
            ranks = evaluate.target_ranks(V, store.item_ids, histories, targets, MAIN_MODE)
            row[label] = {f"Recall@{k}": evaluate.recall(ranks, k) for k in ks}
        out[f"fold{fold}"] = row
    mean = {label: {f"Recall@{k}": float(np.mean([out[f][label][f"Recall@{k}"] for f in out])) for k in ks}
            for label in ("fold", "full_seen", BASELINE)}
    return {"per_fold": out, "mean": mean}


def semantic_section(store: ItemStore, names: list[str], seed: int):
    bow = store.hashtag_bow()
    category = store.table["category_id"].to_numpy() if "category_id" in store.table else None

    def agreement(codes):
        row = {"level1_tags": evaluate.shared_tag_rate(bow, codes),
               "level1_primary_tag_nmi": evaluate.primary_tag_nmi(bow, codes)}
        if category is not None:
            row["level1_category"] = evaluate.label_agreement(codes, category)
        return row

    out = {}
    for name in names:
        codes = store.semantic_ids(name)
        meta = contracts.read_semantic_ids(store.layout.semantic_ids(name, None))[2]
        out[name] = {"stats": meta["stats"], **agreement(codes[:, 0])}
    rng = np.random.default_rng(seed)
    out["random"] = agreement(rng.integers(0, 256, size=len(store)))
    for name in names:
        try:
            folds = [store.semantic_ids(name, k) for k in range(5)]
        except (FileNotFoundError, KeyError, ValueError):
            continue
        full = store.semantic_ids(name)
        out[name]["fold_level1_agreement_nmi"] = [
            float(_nmi(full[:, 0], f[:, 0])) for f in folds]
    return out


def _nmi(a, b) -> float:
    from sklearn.metrics import normalized_mutual_info_score

    return normalized_mutual_info_score(a, b)


def run_records(ranks: dict, data: dict, store: ItemStore, cfg: dict, runs_dir: Path | None):
    """One leaderboard record per (vectors, split) for the main query mode."""
    freq = store.train_freq()
    written = []
    artifact = {"aligned_v1": "artifacts/ws3/vectors_aligned", "fusion_clip": "artifacts/ws3/vectors_clip/fusion_clip"}
    for name in (BASELINE, "aligned_v1"):
        for split, (_, _, targets) in data.items():
            key = f"{name}/{split}/{MAIN_MODE}"
            if key not in ranks:
                continue
            values = ranks[key]
            history_len = 5 if split.endswith("_h5") else 50
            low = [r for r, t in zip(values, targets) if freq[store.index(t)] <= 10]
            summary = metrics.summarize(values, retrieval_ranks=values)
            summary["lowfreq_HR@10"] = evaluate.recall(low, 10)
            summary["lowfreq_Recall@400"] = evaluate.recall(low, 400)
            record = {"run_id": f"ws3-knn-{name}-{MAIN_MODE}-h{history_len}-s{cfg['seed']}", "workstream": "WS3",
                      "split": "val", "protocol": "A", "history_len": history_len, "seed": cfg["seed"],
                      "metrics": summary, "config_sha256": config_hash(cfg), "artifact_dir": artifact[name],
                      "note": f"single-route kNN over {name} vectors, query {MAIN_MODE} (0.75 max + 0.25 last)"}
            written.append(str(contracts.save_run_record(record, runs_dir)))
    return written


def run(store: ItemStore, queries_dir: Path, cfg: dict, out_dir: Path, vectors: list[str], splits: list[str],
        semantic: list[str], save_runs: bool = False, runs_dir: Path | None = None) -> dict:
    ks = cfg["eval_ks"]
    data = {split: holdout(queries_dir, split) for split in splits}
    results, bootstrap, ranks = knn_section(store, data, vectors, ks, out_dir)
    summary = {"config_sha256": config_hash(cfg), "main_mode": MAIN_MODE, "baseline": BASELINE,
               "knn": results, "bootstrap_vs_clip": bootstrap}
    if "aligned_v1" in vectors:
        summary["cross_fit"] = fold_section(store, queries_dir, cfg["folds"], ks)
    if semantic:
        summary["semantic_ids"] = semantic_section(store, semantic, cfg["seed"])
    if save_runs:
        summary["run_records"] = run_records(ranks, data, store, cfg, runs_dir)
    save_json(out_dir / "summary.json", summary)
    return summary
