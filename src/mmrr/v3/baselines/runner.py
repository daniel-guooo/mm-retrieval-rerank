"""One WS2 run = fit (or resume) one baseline config, score the validation table, write outputs.

Outputs (machine-local, ``$MMRR_OUTPUT_ROOT/v3/``):
    user_model/<run_id>/   checkpoint.pt, model.pt, config.json, item_embeddings.npy, item_ids.npy
    eval/<run_id>/         ranks.jsonl (query_id, target, rank, rank_with_history), metrics.json
Final runs also write ``reports/v3/runs/<run_id>.json`` (``record=True``).
"""
from __future__ import annotations

import json
import shutil
import time
from pathlib import Path
from typing import Any

import numpy as np

from mmrr.artifacts import save_json, sha256
from mmrr.v3 import contracts, paths
from mmrr.v3.baselines import classical, evaluate, neural
from mmrr.v3.baselines.data import holdout, load_catalog, queries_path, train_sequences, windows
from mmrr.v3.config import config_hash, load_config, validate

CONFIG = paths.CONFIG_DIR / "baselines.json"
MODELS = ("pop", "itemknn", "gru4rec", "sasrec_ce", "sasrec_bce", "bert4rec", "hstu", "v2_sasrec_bce")
NEURAL = ("gru4rec", "sasrec_ce", "sasrec_bce", "bert4rec", "hstu")
MAX_GRID = 12

NEURAL_SCHEMA = {"encoder": str, "loss": str, "dim": int, "layers": int, "heads": int, "ffn": int,
                 "dropout": float, "lr": float, "weight_decay": float, "batch_size": int, "max_epochs": int,
                 "patience": int, "warmup_epochs": float, "negatives": int, "mask_prob": float,
                 "last_mask_prob": float, "mask_seen": bool}
SCHEMAS = {
    "pop": {},
    "itemknn": {"alpha": float, "shrink": float, "neighbors": int, "window": int, "forward": float,
                "decay": float, "pop_weight": float},
    **{name: NEURAL_SCHEMA for name in NEURAL},
    "v2_sasrec_bce": {"epochs": int, "batch_size": int},
}
FILE_SCHEMA = {"catalog": str, "models": dict, "grids": dict}


def load_file(path: Path = CONFIG) -> dict:
    cfg = load_config(path, FILE_SCHEMA)
    for name in MODELS:
        validate(cfg["models"][name], SCHEMAS[name], f"{path}.models.{name}")
        grid = cfg["grids"].get(name)
        if grid is None:
            continue
        if len(grid["points"]) > MAX_GRID:
            raise ValueError(f"{name}: tuning grid has {len(grid['points'])} points, budget is {MAX_GRID}")
        for i, point in enumerate(grid["points"]):
            validate({**grid["base"], **point}, SCHEMAS[name], f"{path}.grids.{name}.points[{i}]")
    return cfg


def resolve(name: str, overrides: dict | None = None, grid_index: int | None = None, path: Path = CONFIG) -> dict:
    cfg = load_file(path)
    if grid_index is not None:
        grid = cfg["grids"][name]
        model = {**grid["base"], **grid["points"][grid_index]}
    else:
        model = dict(cfg["models"][name])
    model.update(overrides or {})
    return validate(model, SCHEMAS[name], name)


def run_id_for(name: str, history_len: int, seed: int, tag: str | None = None) -> str:
    parts = ["ws2", name.replace("_", "-"), f"h{history_len}"]
    if tag:
        parts.append(tag)
    parts.append(f"s{seed}")
    return "-".join(parts)


def run(name: str, history_len: int, seed: int, *, overrides: dict | None = None, grid_index: int | None = None,
        tag: str | None = None, record: bool = False, max_minutes: float | None = None,
        queries: Path | None = None, config_path: Path = CONFIG, runs_dir: Path | None = None,
        reuse: str | None = None, log=print) -> dict[str, Any]:
    """``reuse``: run id of a finished tuning run with the same config and seed; its checkpoint is
    copied so the final run does not retrain (the checkpoint fingerprint guards the match)."""
    if name not in MODELS:
        raise ValueError(f"unknown model {name!r}; choose {MODELS}")
    model_cfg = resolve(name, overrides, grid_index, config_path)
    file_cfg = load_file(config_path)
    run_id = run_id_for(name, history_len, seed, tag)
    catalog_path = paths.OUTPUT_ROOT / file_cfg["catalog"]
    catalog, catalog_sha = load_catalog(catalog_path)
    val = holdout(catalog, history_len, queries)
    sequences = train_sequences(catalog, queries)
    resolved = {"model": name, "history_len": history_len, "seed": seed, "params": model_cfg,
                "catalog": file_cfg["catalog"], "catalog_sha256": catalog_sha}
    started = time.time()
    training: dict = {}
    if name in NEURAL:
        model_dir = paths.stage_dir("user_model", run_id)
        if reuse and not (model_dir / "checkpoint.pt").exists():
            model_dir.mkdir(parents=True, exist_ok=True)
            shutil.copy2(paths.stage_dir("user_model", reuse) / "checkpoint.pt", model_dir / "checkpoint.pt")
            log(f"{run_id}: reusing the checkpoint of {reuse}")
        data = windows(sequences, history_len)
        log(f"{run_id}: {len(sequences)} users, {len(data)} windows, {catalog.size} items")
        status = neural.train(model_cfg, data, val, catalog.size, history_len, seed, model_dir,
                              max_minutes=max_minutes, log=lambda m: log(f"{run_id} {m}"))
        if status["status"] == "paused":
            log(f"{run_id}: paused after epoch {status['epoch']}; rerun the same command to resume")
            return {"run_id": run_id, "status": "paused", "epoch": status["epoch"]}
        model = neural.export(model_cfg, catalog.size, history_len, model_dir,
                              {**contracts.provenance(), "run_id": run_id, **resolved})
        np.save(model_dir / "item_ids.npy", catalog.item_ids)
        score = neural.score_fn(model, history_len)
        training = {k: status[k] for k in ("best_epoch", "epoch", "train_seconds", "history")}
    elif name == "v2_sasrec_bce":
        from mmrr.v3.baselines import v2_reference

        model_dir = paths.stage_dir("user_model", run_id)
        score = v2_reference.fit_and_score(model_dir, catalog, catalog_path.parent, seed, **model_cfg)
    elif name == "pop":
        score = classical.Popularity(sequences, catalog.size).score
    else:
        score = classical.ItemKNN(sequences, catalog.size, **model_cfg).score
    ranks, with_history = evaluate.rank_holdout(score, val)
    results = evaluate.summarize(ranks, with_history)
    eval_dir = paths.stage_dir("eval", run_id)
    eval_dir.mkdir(parents=True, exist_ok=True)
    contracts.write_rows(eval_dir / "ranks.jsonl", evaluate.rank_rows(val, ranks, with_history),
                         contracts.validate_rank_row)
    config_sha = config_hash(resolved)
    summary = {"run_id": run_id, "workstream": "WS2", "split": "val", "protocol": "A",
               "history_len": history_len, "seed": seed, "metrics": results, "config_sha256": config_sha,
               "artifact_dir": f"eval/{run_id}", "model": name, "config": resolved,
               "rank_rule": evaluate.RANK_RULE, "deterministic": name in ("pop", "itemknn"),
               "queries_sha256": sha256(queries_path(f"val" if history_len == 50 else f"val_h{history_len}",
                                                     queries)),
               "seconds": round(time.time() - started, 1),
               **({"best_epoch": training["best_epoch"], "epochs_run": training["epoch"],
                   "train_seconds": round(training["train_seconds"], 1)} if training else {})}
    save_json(eval_dir / "metrics.json", {**contracts.provenance(), **summary,
                                          "training_curve": training.get("history")})
    if record:
        contracts.save_run_record(summary, runs_dir)
    log(f"{run_id}: HR@10 {results['HR@10']:.4f} NDCG@10 {results['NDCG@10']:.5f} "
        f"Recall@400 {results['Recall@400']:.4f}")
    return {**summary, "status": "done"}


def read_summary(run_id: str) -> dict | None:
    path = paths.stage_dir("eval", run_id) / "metrics.json"
    return json.loads(path.read_text(encoding="utf-8")) if path.exists() else None
