"""Publish WS2 outputs to the shared store (``$MMRR_SHARED_ROOT/artifacts/ws2/``).

- ``user_model(run_id, name)``: an exported neural baseline in the user-model layout of design
  doc 4.2 (model.pt, config.json, item_embeddings.npy, meta.json) plus item_ids.npy,
  item_bias.npy and ``vectors/`` (L2-normalised item vectors in the 4.2 vector contract);
- ``ranks(run_ids, name)``: per-query ranks and metrics of the final runs, for paired comparisons.
"""
from __future__ import annotations

import json
import shutil
import tempfile
from pathlib import Path

import numpy as np

from mmrr.artifacts import save_json
from mmrr.v3 import contracts, paths


def user_model(run_id: str, name: str, note: str = "") -> Path:
    source = paths.stage_dir("user_model", run_id)
    with tempfile.TemporaryDirectory() as tmp:
        stage = Path(tmp) / name
        stage.mkdir()
        for file in ("model.pt", "config.json", "item_embeddings.npy", "item_bias.npy", "item_ids.npy", "meta.json"):
            shutil.copy2(source / file, stage / file)
        ids = np.load(source / "item_ids.npy")
        emb = np.load(source / "item_embeddings.npy")
        unit = emb / np.maximum(np.linalg.norm(emb, axis=1, keepdims=True), 1e-12)
        contracts.write_vectors(stage / "vectors", ids, unit,
                                {"name": f"ws2_{name}", "source": run_id, "normalized": "l2",
                                 "note": "L2-normalised copy of item_embeddings.npy; the model scores with raw "
                                         "dot product + item_bias"})
        eval_summary = paths.stage_dir("eval", run_id) / "metrics.json"
        shutil.copy2(eval_summary, stage / "val_metrics.json")
        return contracts.publish(stage, "WS2", name, note)


def ranks(run_ids: list[str], name: str, note: str = "") -> Path:
    with tempfile.TemporaryDirectory() as tmp:
        stage = Path(tmp) / name
        stage.mkdir()
        index = []
        for run_id in run_ids:
            source = paths.stage_dir("eval", run_id)
            shutil.copy2(source / "ranks.jsonl", stage / f"{run_id}.ranks.jsonl")
            summary = json.loads((source / "metrics.json").read_text(encoding="utf-8"))
            index.append({"run_id": run_id, "model": summary["model"], "history_len": summary["history_len"],
                          "seed": summary["seed"], "metrics": summary["metrics"]})
        save_json(stage / "index.json", {"rank_rule": "see reports/v3/ws2-baselines.md", "runs": index})
        return contracts.publish(stage, "WS2", name, note)
