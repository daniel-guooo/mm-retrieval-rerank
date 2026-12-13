"""Assemble, record and publish a finished WS4 run (design doc 4.2 / 6.3).

A run directory ``user_model/<run_id>/`` holds ``run_config.json`` and one finished directory per fold
(``full``, ``fold0`` .. ``fold4``). ``export.json`` summarises it; ``publish`` copies it to
``artifacts/ws4/<name>/`` for WS5/WS6/WS7.
"""
from __future__ import annotations

import json
from pathlib import Path

from mmrr.artifacts import save_json, sha256
from mmrr.v3 import contracts
from mmrr.v3.eval import metrics
from mmrr.v3.user_model.train import fold_name

EXPORT_FILES = ("model.pt", "config.json", "item_ids.npy", "item_embeddings.npy", "meta.json")
RECORD_METRICS = ("Recall@100", "Recall@200", "Recall@400", "HR@1", "HR@3", "HR@10", "HR@20", "HR@50",
                  "NDCG@3", "NDCG@10", "MRR", "coverage@10", "lowfreq_HR@10", "lowfreq_Recall@400", "p95_ms")


def check_fold(directory: Path) -> dict:
    missing = [name for name in EXPORT_FILES if not (directory / name).exists()]
    if missing:
        raise FileNotFoundError(f"{directory}: unfinished fold, missing {missing}")
    if (directory / "checkpoint.pt").exists():
        raise ValueError(f"{directory}: stale checkpoint next to a finished model")
    meta = json.loads((directory / "meta.json").read_text(encoding="utf-8"))
    for name, digest in meta["sha256"].items():
        if sha256(directory / name) != digest:
            raise ValueError(f"{directory}/{name}: checksum mismatch")
    return meta


def assemble(directory: Path, folds: list[int | None]) -> dict:
    run_config = json.loads((directory / "run_config.json").read_text(encoding="utf-8"))
    entries, item_hash = {}, None
    for fold in folds:
        meta = check_fold(directory / fold_name(fold))
        if meta["config_sha256"] != run_config["config_sha256"] or meta["seed"] != run_config["seed"]:
            raise ValueError(f"{directory / fold_name(fold)}: config or seed differs from run_config.json")
        if meta.get("fold") != fold:
            raise ValueError(f"{directory / fold_name(fold)}: meta fold {meta.get('fold')} != {fold}")
        digest = meta["sha256"]["item_ids.npy"]
        if item_hash is not None and digest != item_hash:
            raise ValueError("folds use different item catalogs")
        item_hash = digest
        entries[fold_name(fold)] = {"best_epoch": meta["best_epoch"], "epochs_run": meta["epochs_run"],
                                    "best_val_NDCG@10": meta["best_val_NDCG@10"],
                                    "n_train_users": meta["n_train_users"],
                                    "n_train_targets": meta["n_train_targets"], "sha256": meta["sha256"]}
    summary = {**contracts.provenance(), "run_id": directory.name, "config": run_config["config"],
               "config_sha256": run_config["config_sha256"], "seed": run_config["seed"],
               "item_ids_sha256": item_hash, "folds": entries}
    full = directory / "full" / "metrics_val.json"
    if full.exists():
        summary["val"] = {k: v for k, v in json.loads(full.read_text(encoding="utf-8")).items() if k != "groups"}
    ranks = directory / "full" / "ranks_val.jsonl"
    if ranks.exists():
        summary["paired_vs_v2"] = paired_vs_v2(ranks)
    save_json(directory / "export.json", summary)
    return summary


def paired_vs_v2(ranks_path: Path, baseline: dict | None = None) -> dict | None:
    """Paired bootstrap (2,000 user resamples) of the full model's own ranking against frozen V2 (val)."""
    try:
        baseline = baseline if baseline is not None else metrics.v2_reference_ranks("val")
    except FileNotFoundError:
        return None
    variant = metrics.by_user(metrics.read_ranks(ranks_path))
    if set(variant) != set(baseline):
        return None
    return {metric: metrics.paired_bootstrap(baseline, variant, metric) for metric in ("HR@10", "NDCG@10")}


def run_record(summary: dict, artifact_dir: str, note: str = "") -> dict:
    if "val" not in summary:
        raise ValueError("run record needs the full model's validation metrics")
    val = summary["val"]
    return {"run_id": summary["run_id"], "workstream": "WS4", "split": "val", "protocol": "A",
            "history_len": summary["config"]["history_len"], "seed": summary["seed"],
            "metrics": {k: val[k] for k in RECORD_METRICS if k in val and val[k] is not None},
            "config_sha256": summary["config_sha256"], "artifact_dir": artifact_dir,
            "item_encoding": summary["config"]["item_encoding"], "loss": summary["config"]["loss"],
            "folds": sorted(summary["folds"]), "paired_vs_v2": summary.get("paired_vs_v2"), "note": note}
