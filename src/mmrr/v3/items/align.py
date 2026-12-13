"""v3-align: behaviour-aligned content vectors, QARM style (design doc 5.2).

Frozen content features [CLIP text, CLIP cover, hashtag embedding bag] -> 2-layer MLP -> 128-d
L2-normalized vector. Trained with in-batch InfoNCE on positive item pairs from training users
(transition within ``align_window`` steps, same-user co-occurrence), sampled with popularity
damping, logQ-corrected for in-batch sampling frequency, temperature ``align_temperature``.

Only content goes into the encoder (no item ids), so items never seen in training still get a
vector. The full version uses every training user; ``fold{k}`` uses only the users outside fold
k, so cross-fitted features for fold-k users never see their own behaviour.
"""
from __future__ import annotations

import math
import time
from pathlib import Path

import numpy as np

from mmrr.artifacts import sha256
from mmrr.v3 import contracts
from mmrr.v3.config import sidecar
from mmrr.v3.items import features
from mmrr.v3.items.behavior import TrainingBehavior, frequency, item_index, pair_weights, positive_pairs

NAME = "aligned_v1"
MAX_TAGS = 8
DENSE_INPUTS = ("text_clip", "cover_clip")  # plus "hashtags" (embedding bag) and "category" (one-hot)


def vector_dir(items_root: Path, name: str, fold: int | None) -> Path:
    base = Path(items_root) / "vectors" / name
    return base if fold is None else base / f"fold{fold}"


def model_inputs(items_root: Path, cfg: dict):
    """Dense (N, D) float32 features, padded tag ids (N, MAX_TAGS) and the tag vocabulary size."""
    table = features.load_table(items_root)
    blocks = []
    item_ids = None
    for name in cfg["align_inputs"]:
        if name == "hashtags":
            continue
        if name == "category":
            ids = table["category_id"].to_numpy()
            onehot = np.zeros((len(ids), int(ids.max()) + 1), dtype=np.float32)
            onehot[np.arange(len(ids)), ids] = 1.0
            blocks.append(onehot[:, 1:])  # unknown category = all zeros
            continue
        if name not in DENSE_INPUTS:
            raise ValueError(f"unknown align input {name!r}")
        ids, vectors, _ = contracts.read_vectors(Path(items_root) / "vectors" / name)
        if item_ids is not None and not np.array_equal(ids, item_ids):
            raise contracts.ContractError(f"{name}: item_ids differ from other inputs")
        item_ids = ids
        if name == "cover_clip":
            mask = table["has_cover"].to_numpy(dtype=np.float32)[:, None]
            blocks += [vectors * mask, mask]
        else:
            blocks.append(vectors)
    if item_ids is None:
        raise ValueError("align_inputs needs at least one dense input")
    if not np.array_equal(item_ids, table["item_id"].to_numpy()):
        raise contracts.ContractError("item_table and vectors disagree on item order")
    n_tags = 0
    tags = np.zeros((len(item_ids), MAX_TAGS), dtype=np.int64)
    if "hashtags" in cfg["align_inputs"]:
        n_tags = len(features.load_vocab(items_root))
        tags[:] = n_tags  # padding index
        for row, ids in enumerate(table["hashtag_ids"]):
            ids = ids[:MAX_TAGS]
            tags[row, :len(ids)] = ids
    return item_ids, np.concatenate(blocks, axis=1).astype(np.float32), tags, n_tags


def _module(dense_dim: int, n_tags: int, cfg: dict):
    import torch
    from torch import nn

    class Aligner(nn.Module):
        def __init__(self):
            super().__init__()
            self.tag_dim = cfg["align_tag_dim"] if n_tags else 0
            self.tags = nn.Embedding(n_tags + 1, self.tag_dim, padding_idx=n_tags) if n_tags else None
            self.mlp = nn.Sequential(nn.Linear(dense_dim + self.tag_dim, cfg["align_hidden"]), nn.GELU(),
                                     nn.Dropout(cfg["align_dropout"]),
                                     nn.Linear(cfg["align_hidden"], cfg["align_dim"]))

        def forward(self, dense, tags):
            parts = [dense]
            if self.tags is not None:
                emb = self.tags(tags)
                count = (tags != self.tags.padding_idx).sum(dim=1, keepdim=True).clamp(min=1)
                parts.append(emb.sum(dim=1) / count)
            return nn.functional.normalize(self.mlp(torch.cat(parts, dim=1)), dim=-1)

    return Aligner()


def fit(dense: np.ndarray, tags: np.ndarray, n_tags: int, a: np.ndarray, b: np.ndarray, weights: np.ndarray,
        cfg: dict, seed: int, log=None):
    """Train one aligner; returns (unit vectors (N, d) float32, state_dict, history)."""
    import torch
    import torch.nn.functional as F

    if len(a) == 0:
        raise ValueError("no positive pairs to train on")
    torch.set_num_threads(cfg["align_threads"])
    torch.use_deterministic_algorithms(True)
    torch.manual_seed(seed)
    generator = torch.Generator().manual_seed(seed)
    dense_t = torch.from_numpy(dense)
    tags_t = torch.from_numpy(tags)
    a_t = torch.from_numpy(a.astype(np.int64))
    b_t = torch.from_numpy(b.astype(np.int64))
    w_t = torch.from_numpy(weights / weights.sum())
    n_items = len(dense)
    # Probability that an item is drawn on each side of a sampled pair, for the logQ correction.
    q_b = np.bincount(b, weights=weights, minlength=n_items) / weights.sum()
    q_a = np.bincount(a, weights=weights, minlength=n_items) / weights.sum()
    log_qb = torch.from_numpy(np.log(np.maximum(q_b, 1e-12))).float()
    log_qa = torch.from_numpy(np.log(np.maximum(q_a, 1e-12))).float()

    model = _module(dense.shape[1], n_tags, cfg)
    optimizer = torch.optim.AdamW(model.parameters(), lr=cfg["align_lr"], weight_decay=cfg["align_weight_decay"])
    batch, tau = cfg["align_batch"], cfg["align_temperature"]
    steps_per_epoch = max(1, math.ceil(len(a) / batch))
    total = steps_per_epoch * cfg["align_epochs"]
    warmup = max(1, total // 20)
    schedule = torch.optim.lr_scheduler.LambdaLR(
        optimizer, lambda s: min(1.0, (s + 1) / warmup) * (0.1 + 0.9 * 0.5 * (1 + math.cos(math.pi * s / total))))
    history = []
    eye = None
    started = time.perf_counter()
    for epoch in range(cfg["align_epochs"]):
        model.train()
        draws = torch.multinomial(w_t, steps_per_epoch * batch, replacement=True, generator=generator)
        running = 0.0
        for step in range(steps_per_epoch):
            pick = draws[step * batch:(step + 1) * batch]
            ia, ib = a_t[pick], b_t[pick]
            unique, inverse = torch.unique(torch.cat([ia, ib]), return_inverse=True)
            z = model(dense_t[unique], tags_t[unique])
            za, zb = z[inverse[:len(pick)]], z[inverse[len(pick):]]
            if eye is None or eye.shape[0] != len(pick):
                eye = torch.eye(len(pick), dtype=torch.bool)
                target = torch.arange(len(pick))
            sim = za @ zb.T / tau
            losses = []
            for logits, anchor, cand, log_q in ((sim, ia, ib, log_qb), (sim.T, ib, ia, log_qa)):
                if cfg["align_logq"]:
                    logits = logits - log_q[cand][None, :]
                clash = ((cand[None, :] == cand[:, None]) | (cand[None, :] == anchor[:, None])) & ~eye
                losses.append(F.cross_entropy(logits.masked_fill(clash, float("-inf")), target))
            loss = 0.5 * (losses[0] + losses[1])
            optimizer.zero_grad(set_to_none=True)
            loss.backward()
            optimizer.step()
            schedule.step()
            running += float(loss.detach())
        history.append({"epoch": epoch + 1, "loss": running / steps_per_epoch,
                        "seconds": round(time.perf_counter() - started, 1)})
        if log:
            log(f"epoch {epoch + 1}/{cfg['align_epochs']} loss {history[-1]['loss']:.4f} "
                f"({history[-1]['seconds']}s)")
    model.eval()
    with torch.no_grad():
        out = torch.cat([model(dense_t[s:s + 4096], tags_t[s:s + 4096]) for s in range(0, n_items, 4096)])
    vectors = F.normalize(out, dim=-1).numpy().astype(np.float32)
    return vectors, {k: v.clone() for k, v in model.state_dict().items()}, history


def run(data_root: Path, items_root: Path, cfg: dict, fold: int | None, name: str = NAME, log=None,
        behavior: TrainingBehavior | None = None, model_seed: int | None = None) -> dict:
    """Fit and write vectors/<name>[/fold{k}]/; skips a version whose meta.json already exists.

    ``cfg["seed"]`` fixes the fold assignment (shared with the WS0 query tables); ``model_seed``
    (default: the same value) only changes initialization and pair sampling, for seed replicates.
    """
    import torch

    target = vector_dir(items_root, name, fold)
    if (target / "meta.json").exists():
        return {"fold": fold, "skipped": True, "path": str(target)}
    behavior = behavior or TrainingBehavior.load(data_root, cfg["dataset"], cfg["folds"], cfg["seed"])
    item_ids, dense, tags, n_tags = model_inputs(items_root, cfg)
    index = item_index(item_ids)
    users = behavior.users_for(fold)
    freq = frequency(users, index)
    a, b, kind = positive_pairs(users, index, cfg["align_window"], cfg["align_positive_pairs"],
                                cfg["align_co_occurrence_span"])
    weights = pair_weights(a, b, kind, freq, cfg["align_kind_weights"], cfg["align_popularity"])
    seed = (cfg["seed"] if model_seed is None else model_seed) + (0 if fold is None else fold + 1)
    vectors, state, history = fit(dense, tags, n_tags, a, b, weights, cfg, seed, log=log)
    target.mkdir(parents=True, exist_ok=True)
    torch.save(state, target / "aligner.pt")
    excluded = sorted(behavior.excluded_users(fold))
    meta = {"name": name, "source": "QARM-style InfoNCE aligner over " + "+".join(cfg["align_inputs"]),
            **sidecar(cfg), "seed": seed, "split": "train", "fold": fold, "l2_normalized": True,
            "uses_behavior": True, "train_users": len(users), "excluded_users": len(excluded),
            "excluded_users_sha256": _users_digest(excluded),
            "pairs": {"total": int(len(a)), "transition": int((kind == 0).sum()),
                      "co_occurrence": int((kind == 1).sum())},
            "items_in_pairs": int(len(np.union1d(a, b))), "history": history,
            "aligner_sha256": sha256(target / "aligner.pt"),
            "inputs_sha256": {"train.tsv": sha256(Path(data_root) / cfg["dataset"] / "train.tsv"),
                              "item_table.parquet": sha256(Path(items_root) / "item_table.parquet")}}
    contracts.write_vectors(target, item_ids, vectors, meta)
    return {"fold": fold, "skipped": False, "path": str(target), "pairs": int(len(a)),
            "final_loss": history[-1]["loss"], "seconds": history[-1]["seconds"]}


def _users_digest(users) -> str:
    import hashlib

    return hashlib.sha256("\n".join(users).encode("utf-8")).hexdigest()
