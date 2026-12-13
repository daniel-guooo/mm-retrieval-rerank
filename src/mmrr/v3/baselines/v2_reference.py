"""The V2 SASRec-BCE retriever exactly as V2 trained it (``mmrr.sequence``), scored with the WS2
full-catalog evaluation so it can be compared pairwise with SASRec-CE.

V2 recipe: causal SASRec, 5-item windows, width 64, 2 layers, 2 heads, 8 uniform negatives with
binary cross-entropy, AdamW lr 1e-3, batch 256, 3 epochs; items never seen in training are not
retrievable (V2 ``SequenceSearch`` behaviour, kept here).
"""
from __future__ import annotations

from pathlib import Path

import numpy as np
import torch

from mmrr.artifacts import load_json
from mmrr.sequence import SASRec, fit_sequence
from mmrr.v3.baselines.data import Catalog


def fit_and_score(model_dir: Path, catalog: Catalog, cache: Path, seed: int, *, epochs: int, batch_size: int):
    if not (model_dir / "sequence.pt").exists():
        fit_sequence("microlens", cache, model_dir, epochs=epochs, seed=seed, threads=torch.get_num_threads(),
                     batch_size=batch_size, device="cpu")
    meta = load_json(model_dir / "sequence.json")
    saved = torch.load(model_dir / "sequence.pt", map_location="cpu", weights_only=True)
    if meta["model"]["n_items"] != catalog.size:
        raise ValueError("V2 SASRec catalog differs from the WS2 catalog")
    model = SASRec(**meta["model"]).eval()
    model.load_state_dict(saved["state"])
    length = meta["model"]["length"]
    eligible = torch.zeros(catalog.size + 1, dtype=torch.bool)
    eligible[saved["seen"]] = True

    def score(histories: list[np.ndarray]) -> torch.Tensor:
        cut = [h[-length:] for h in histories]
        tokens = torch.zeros(len(cut), length, dtype=torch.long)
        for b, h in enumerate(cut):
            tokens[b, : len(h)] = torch.as_tensor(h)
        with torch.inference_mode():
            last = model(tokens)[torch.arange(len(cut)), [len(h) - 1 for h in cut]]
            scores = last @ model.items.weight.T
        return scores.masked_fill(~eligible, float("-inf"))

    return score
