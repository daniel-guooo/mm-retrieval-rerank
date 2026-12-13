"""Training loop shared by the neural baselines, with checkpoint/resume and early stopping.

Losses:
- ``ce``: full softmax cross-entropy over all N catalog items at every supervised position;
  items already in the user's prefix are masked out of the softmax (design doc 6.2);
- ``bce``: V2's SASRec loss (``mmrr.sequence``): one positive against 8 uniform negatives drawn
  from items seen in training, negatives that hit the positive or the prefix are ignored;
- ``cloze``: BERT4Rec masked-item prediction with the same full softmax.

Each epoch ends with a validation pass (NDCG@10 on the tier's validation table); the best epoch
is kept and training stops after ``patience`` epochs without improvement. A checkpoint is
written after every epoch so a run can be stopped (``max_minutes``) and resumed.
"""
from __future__ import annotations

import copy
import json
import time
from pathlib import Path

import numpy as np
import torch
import torch.nn.functional as F

from mmrr.artifacts import atomic_path, save_json
from mmrr.v3.baselines import evaluate
from mmrr.v3.baselines.data import Holdout, Windows
from mmrr.v3.baselines.models import ENCODERS, SeqEncoder
from mmrr.v3.config import config_hash

def build_model(cfg: dict, n_items: int, history_len: int) -> SeqEncoder:
    cls = ENCODERS[cfg["encoder"]]
    return cls(n_items, dim=cfg["dim"], max_len=history_len, dropout=cfg["dropout"], layers=cfg["layers"],
               heads=cfg["heads"], ffn=cfg["ffn"])


# ---------------------------------------------------------------- batches

def batch_order(windows: Windows, batch_size: int, rng: np.random.Generator) -> list[np.ndarray]:
    """Shuffle, then sort inside chunks of 50 batches by length so padding stays small."""
    order = rng.permutation(len(windows))
    lengths = np.array([len(t) for t in windows.tokens])
    batches = []
    chunk = batch_size * 50
    for start in range(0, len(order), chunk):
        part = order[start:start + chunk]
        part = part[np.argsort(lengths[part], kind="stable")]
        batches.extend(part[i:i + batch_size] for i in range(0, len(part), batch_size))
    rng.shuffle(batches)
    return batches


def causal_batch(windows: Windows, index: np.ndarray):
    """Inputs (B, T), labels (B, T) with 0 where no loss is taken."""
    width = max(len(windows.tokens[i]) for i in index) - 1
    inputs = torch.zeros(len(index), width, dtype=torch.long)
    labels = torch.zeros(len(index), width, dtype=torch.long)
    for b, i in enumerate(index):
        w = torch.as_tensor(windows.tokens[i])
        m = len(w) - 1
        inputs[b, :m] = w[:-1]
        first = int(windows.supervise_from[i]) - 1
        labels[b, first:m] = w[1 + first:]
    return inputs, labels


def cloze_batch(windows: Windows, index: np.ndarray, mask_token: int, mask_prob: float, last_prob: float,
                rng: np.random.Generator):
    width = max(len(windows.tokens[i]) for i in index)
    inputs = torch.zeros(len(index), width, dtype=torch.long)
    labels = torch.zeros(len(index), width, dtype=torch.long)
    for b, i in enumerate(index):
        w = np.asarray(windows.tokens[i])
        m = len(w)
        if windows.supervise_from[i] > 1 or rng.random() < last_prob:
            masked = np.zeros(m, dtype=bool)
            masked[-1] = True
        else:
            masked = rng.random(m) < mask_prob
            if not masked.any():
                masked[rng.integers(m)] = True
        tokens = w.copy()
        tokens[masked] = mask_token
        inputs[b, :m] = torch.as_tensor(tokens)
        labels[b, :m] = torch.as_tensor(np.where(masked, w, 0))
    return inputs, labels


# ---------------------------------------------------------------- losses

NEG = -1e30


def masked_columns(inputs: torch.Tensor, rows: torch.Tensor, cols: torch.Tensor, target: torch.Tensor,
                   causal: bool, mask_token: int, mask_seen: bool) -> torch.Tensor:
    """(P, 1 + T) column indices to drop from each softmax: padding (0) plus, with ``mask_seen``,
    the items visible to that position (its prefix, or the whole cloze input), never the target."""
    pad = torch.zeros(len(rows), 1, dtype=torch.long)
    if not mask_seen:
        return pad
    visible = inputs[rows].clone()
    visible[visible == mask_token] = 0
    if causal:
        visible[torch.arange(visible.shape[1])[None, :] > cols[:, None]] = 0
    visible[visible == target[:, None]] = 0
    return torch.cat([pad, visible], dim=1)


def ce_loss(model: SeqEncoder, inputs, labels, mask_seen: bool) -> tuple[torch.Tensor, int]:
    hidden = model(inputs)
    rows, cols = labels.nonzero(as_tuple=True)
    target = labels[rows, cols]
    logits = torch.addmm(model.bias, hidden[rows, cols], model.output_table().T)
    logits.scatter_(1, masked_columns(inputs, rows, cols, target, model.causal, model.mask_token, mask_seen), NEG)
    return F.cross_entropy(logits, target), len(target)


def bce_loss(model: SeqEncoder, inputs, labels, seen_items: torch.Tensor, negatives: int):
    hidden = model(inputs)
    rows, cols = labels.nonzero(as_tuple=True)
    target = labels[rows, cols]
    h = hidden[rows, cols]
    neg = seen_items[torch.randint(len(seen_items), (len(target), negatives))]
    prefix = inputs[rows]
    prefix = torch.where(torch.arange(prefix.shape[1])[None, :] <= cols[:, None], prefix, 0)
    valid = (neg != target[:, None]) & ~(neg[:, :, None] == prefix[:, None, :]).any(dim=2)
    pos = (h * model.items(target)).sum(-1) + model.bias[target]
    negs = torch.einsum("pd,pkd->pk", h, model.items(neg)) + model.bias[neg]
    loss = F.softplus(-pos).mean() + (F.softplus(negs) * valid).sum() / valid.sum().clamp_min(1)
    return loss, len(target)


# ---------------------------------------------------------------- scoring

def score_fn(model: SeqEncoder, history_len: int):
    def run(histories: list[np.ndarray]) -> torch.Tensor:
        model.eval()
        with torch.inference_mode():
            cut = [torch.as_tensor(h[-history_len:]) for h in histories]
            return model.logits(model.state(cut))
    return run


# ---------------------------------------------------------------- training

def _save_checkpoint(path: Path, payload: dict) -> None:
    with atomic_path(path) as temp:
        torch.save(payload, temp)


def train(cfg: dict, windows: Windows, val: Holdout, n_items: int, history_len: int, seed: int,
          run_dir: Path, *, max_minutes: float | None = None, log=print) -> dict:
    """Train (or resume) one configuration. Returns a status dict; status 'done' or 'paused'."""
    run_dir.mkdir(parents=True, exist_ok=True)
    checkpoint = run_dir / "checkpoint.pt"
    torch.manual_seed(seed)
    model = build_model(cfg, n_items, history_len)
    optimizer = torch.optim.AdamW(model.parameters(), lr=cfg["lr"], weight_decay=cfg["weight_decay"])
    rng = np.random.default_rng(seed)
    state = {"epoch": 0, "best": -1.0, "best_epoch": 0, "bad": 0, "history": [], "steps": 0,
             "train_seconds": 0.0, "done": False}
    best_state = None
    fingerprint = config_hash({**cfg, "history_len": history_len, "seed": seed, "n_items": n_items})
    if checkpoint.exists():
        saved = torch.load(checkpoint, map_location="cpu", weights_only=False)
        if saved.get("fingerprint") != fingerprint:
            raise ValueError(f"{checkpoint} belongs to another configuration; delete it or use a new run id")
        model.load_state_dict(saved["model"])
        optimizer.load_state_dict(saved["optimizer"])
        rng.bit_generator.state = saved["rng"]
        torch.set_rng_state(saved["torch_rng"])
        state, best_state = saved["state"], saved["best_state"]
        log(f"resumed at epoch {state['epoch']} (best NDCG@10 {state['best']:.5f} @ {state['best_epoch']})")
    if state["done"]:
        return {**state, "status": "done"}
    seen_items = torch.unique(torch.as_tensor(np.concatenate(windows.tokens)))
    steps_per_epoch = (len(windows) + cfg["batch_size"] - 1) // cfg["batch_size"]
    warmup = max(1, int(cfg["warmup_epochs"] * steps_per_epoch))
    started = time.time()
    while state["epoch"] < cfg["max_epochs"]:
        if max_minutes is not None and (time.time() - started) / 60 > max_minutes:
            return {**state, "status": "paused"}
        tick = time.time()
        model.train()
        total = count = 0.0
        for index in batch_order(windows, cfg["batch_size"], rng):
            for group in optimizer.param_groups:
                group["lr"] = cfg["lr"] * min(1.0, (state["steps"] + 1) / warmup)
            if cfg["loss"] == "cloze":
                inputs, labels = cloze_batch(windows, index, model.mask_token, cfg["mask_prob"],
                                             cfg["last_mask_prob"], rng)
                loss, n = ce_loss(model, inputs, labels, cfg["mask_seen"])
            else:
                inputs, labels = causal_batch(windows, index)
                if cfg["loss"] == "ce":
                    loss, n = ce_loss(model, inputs, labels, cfg["mask_seen"])
                else:
                    loss, n = bce_loss(model, inputs, labels, seen_items, cfg["negatives"])
            optimizer.zero_grad(set_to_none=True)
            loss.backward()
            torch.nn.utils.clip_grad_norm_(model.parameters(), 5.0)
            optimizer.step()
            state["steps"] += 1
            total += loss.item() * n
            count += n
        ranks, _ = evaluate.rank_holdout(score_fn(model, history_len), val)
        ndcg = evaluate.ndcg10(ranks)
        hr10 = float(np.mean((ranks > 0) & (ranks <= 10)))
        state["epoch"] += 1
        state["train_seconds"] += time.time() - tick
        state["history"].append({"epoch": state["epoch"], "loss": total / max(count, 1), "val_NDCG@10": ndcg,
                                 "val_HR@10": hr10, "seconds": round(time.time() - tick, 1)})
        if ndcg > state["best"]:
            state.update(best=ndcg, best_epoch=state["epoch"], bad=0)
            best_state = copy.deepcopy(model.state_dict())
        else:
            state["bad"] += 1
        log(f"epoch {state['epoch']}: loss {total / max(count, 1):.4f} val NDCG@10 {ndcg:.5f} HR@10 {hr10:.4f} "
            f"({time.time() - tick:.0f}s, best {state['best']:.5f} @ {state['best_epoch']})")
        state["done"] = state["bad"] >= cfg["patience"] or state["epoch"] >= cfg["max_epochs"]
        _save_checkpoint(checkpoint, {"fingerprint": fingerprint, "model": model.state_dict(), "optimizer": optimizer.state_dict(),
                                      "rng": rng.bit_generator.state, "torch_rng": torch.get_rng_state(),
                                      "state": state, "best_state": best_state})
        if state["done"]:
            break
    return {**state, "status": "done"}


def export(cfg: dict, n_items: int, history_len: int, run_dir: Path, meta: dict) -> SeqEncoder:
    """Write model.pt (best epoch), config.json, item_embeddings.npy and meta.json (design doc 6.3)."""
    saved = torch.load(run_dir / "checkpoint.pt", map_location="cpu", weights_only=False)
    model = build_model(cfg, n_items, history_len)
    model.load_state_dict(saved["best_state"])
    model.eval()
    torch.save(model.state_dict(), run_dir / "model.pt")
    save_json(run_dir / "config.json", {**cfg, "n_items": n_items, "history_len": history_len})
    np.save(run_dir / "item_embeddings.npy", model.item_embeddings().detach().numpy().astype(np.float32))
    np.save(run_dir / "item_bias.npy", model.bias.detach().numpy()[1:].astype(np.float32))
    save_json(run_dir / "meta.json", {**meta, "training": saved["state"]})
    return model


def load(run_dir: Path) -> tuple[SeqEncoder, dict]:
    cfg = json.loads((run_dir / "config.json").read_text(encoding="utf-8"))
    model = build_model(cfg, cfg["n_items"], cfg["history_len"])
    model.load_state_dict(torch.load(run_dir / "model.pt", map_location="cpu", weights_only=True))
    return model.eval(), cfg
