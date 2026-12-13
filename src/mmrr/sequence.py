"""Causal SASRec next-item retrieval with tied item embeddings."""
from __future__ import annotations

from itertools import islice

import numpy as np
import torch
import torch.nn.functional as F
from torch import nn

from mmrr.artifacts import load_json, new_directory, save_json, sha256
from mmrr.data.loaders import read_interactions
from mmrr.paths import DATA_ROOT


class SASRec(nn.Module):
    def __init__(self, n_items, length=5, width=64, heads=2, layers=2, dropout=0.2):
        super().__init__()
        self.items = nn.Embedding(n_items + 1, width, padding_idx=0)
        self.positions = nn.Embedding(length, width)
        layer = nn.TransformerEncoderLayer(width, heads, width * 2, dropout, batch_first=True, norm_first=True)
        self.encoder = nn.TransformerEncoder(layer, layers, norm=nn.LayerNorm(width), enable_nested_tensor=False)
        self.dropout = nn.Dropout(dropout)
        self.register_buffer("causal", torch.ones(length, length, dtype=torch.bool).triu(1), persistent=False)
        nn.init.normal_(self.items.weight, std=width ** -0.5)
        with torch.no_grad():
            self.items.weight[0].zero_()
        nn.init.normal_(self.positions.weight, std=width ** -0.5)

    def forward(self, items):
        n = items.shape[1]
        x = self.dropout(self.items(items) + self.positions.weight[:n])
        return self.encoder(x, mask=self.causal[:n, :n])


def training_windows(sequences, item_rows, length):
    windows = []
    for seq in sequences:
        tokens = [item_rows[item] for item in seq]
        for start in range(0, len(tokens) - 1, length):
            window = tokens[start:start + length + 1]
            windows.append(window + [0] * (length + 1 - len(window)))
    if not windows:
        raise ValueError("SASRec needs training sequences with at least one transition")
    return torch.tensor(windows, dtype=torch.long)


def fit_sequence(dataset, cache, output, *, epochs, seed, threads, batch_size, device):
    ids_path = cache / "item_ids.npy"
    ids = np.load(ids_path, allow_pickle=False)
    config = {"n_items": len(ids), "length": 5, "width": 64, "heads": 2, "layers": 2, "dropout": 0.2}
    item_rows = {item: idx for idx, item in enumerate(ids.tolist(), 1)}
    if ids.ndim != 1 or len(item_rows) != len(ids) or not len(ids) or np.any(ids[1:] <= ids[:-1]):
        raise ValueError("SASRec requires unique ascending catalog IDs")
    interactions = read_interactions(dataset, "train")
    windows = training_windows((seq for _, seq in interactions), item_rows, config["length"])
    seen = torch.unique(windows)
    seen = seen[seen > 0].to(device)
    if len(seen) < 2:
        raise ValueError("SASRec needs at least two observed items")
    torch.set_num_threads(threads)
    torch.manual_seed(seed)
    model = SASRec(**config).to(device)
    optimizer = torch.optim.AdamW(model.parameters(), lr=0.001)
    history = []
    with new_directory(output) as stage:
        for epoch in range(epochs):
            order = torch.randperm(len(windows))
            total = count = 0
            for batch in order.split(batch_size):
                tokens = windows[batch].to(device)
                source, target = tokens[:, :-1], tokens[:, 1:]
                active = target != 0
                encoded = model(source)[active]
                positive = target[active]
                negatives = seen[torch.randint(len(seen), (len(positive), 8), device=device)]
                valid = (negatives != positive[:, None]) & ~(negatives[:, :, None] == source[active.nonzero()[:, 0], None, :]).any(dim=2)
                pos_score = (encoded * model.items(positive)).sum(dim=-1)
                neg_score = torch.einsum("nd,nkd->nk", encoded, model.items(negatives))
                loss = F.softplus(-pos_score).mean() + (F.softplus(neg_score) * valid).sum() / valid.sum().clamp_min(1)
                optimizer.zero_grad(set_to_none=True)
                loss.backward()
                torch.nn.utils.clip_grad_norm_(model.parameters(), 5.0)
                optimizer.step()
                total += loss.item() * len(positive)
                count += len(positive)
            history.append(total / count)
            print(f"SASRec epoch {epoch + 1}/{epochs}: loss={history[-1]:.5f}, transitions={count}", flush=True)
        weights = stage / "sequence.pt"
        torch.save({"state": model.cpu().state_dict(), "seen": seen.cpu()}, weights)
        save_json(stage / "sequence.json", {
            "dataset": dataset, "model": config, "seed": seed, "epochs": epochs,
            "train_sha256": sha256(DATA_ROOT / dataset / "train.tsv"), "catalog_sha256": sha256(ids_path),
            "model_sha256": sha256(weights), "loss": history, "n_windows": len(windows),
            "n_train_users": len(interactions), "n_seen_items": len(seen),
        }, meta=True)


class SequenceSearch:
    def __init__(self, dataset, cache, path):
        torch.set_num_threads(1)
        weights = path / "sequence.pt"
        meta = load_json(path / "sequence.json")
        ids_path = cache / "item_ids.npy"
        if (meta["dataset"] != dataset or meta["catalog_sha256"] != sha256(ids_path)
                or meta["train_sha256"] != sha256(DATA_ROOT / dataset / "train.tsv")
                or meta["model_sha256"] != sha256(weights)):
            raise ValueError("SASRec artifact does not match the training split or catalog")
        saved = torch.load(weights, map_location="cpu", weights_only=True)
        self.ids = np.load(ids_path, allow_pickle=False)
        self.seen = saved["seen"]
        self.item_rows = {self.ids[idx - 1].item(): idx for idx in self.seen.tolist()}
        self.model = SASRec(**meta["model"]).eval()
        self.model.load_state_dict(saved["state"])
        self.length = meta["model"]["length"]
        self.hash = meta["model_sha256"]

    def retrieve(self, sequences, k, batch_size=128):
        iterator = iter(sequences)
        while batch := list(islice(iterator, batch_size)):
            histories = [[self.item_rows.get(item, 0) for item in seq.history[-self.length:]] for seq in batch]
            tokens = torch.tensor([h + [0] * (self.length - len(h)) for h in histories])
            with torch.inference_mode():
                last = self.model(tokens)[torch.arange(len(batch)), [len(h) - 1 for h in histories]]
                scores = (last @ self.model.items.weight.T).numpy()
            for seq, row in zip(batch, scores, strict=True):
                eligible = torch.zeros(len(self.ids) + 1, dtype=torch.bool)
                eligible[self.seen] = True
                eligible[[self.item_rows.get(item, 0) for item in seq.history]] = False
                row[~eligible.numpy()] = -np.inf
                order = np.argsort(-row, kind="stable")[:k]
                yield {int(self.ids[idx - 1]): float(row[idx]) for idx in order if np.isfinite(row[idx])}
