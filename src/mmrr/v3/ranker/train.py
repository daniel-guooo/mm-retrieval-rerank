"""v3-fit-ranker: train the WS6 ranker on prepared groups with early stopping on the fixed
validation pool (design doc 8.3). Restartable: ``last.pt`` is written after every epoch."""
from __future__ import annotations

import json
import time
from pathlib import Path

import numpy as np
import torch

from mmrr.artifacts import sha256
from mmrr.v3 import contracts
from mmrr.v3.config import config_hash
from mmrr.v3.ranker import features as F
from mmrr.v3.ranker.groups import load_groups
from mmrr.v3.ranker.model import RankerNet, group_loss

FULL_TABLE = 5  # content-table index of the full (validation / serving) tables


def to_rows(item_ids: np.ndarray, raw: np.ndarray) -> np.ndarray:
    """Vectorised raw id -> model row (item_ids ascending). -1 -> PAD, unknown -> UNKNOWN."""
    position = np.searchsorted(item_ids, raw)
    position = np.clip(position, 0, len(item_ids) - 1)
    known = item_ids[position] == raw
    return np.where(raw < 0, F.PAD, np.where(known, position + F.ROW_OFFSET, F.UNKNOWN)).astype(np.int64)


def item_tables(store, cfg) -> tuple[np.ndarray, torch.Tensor]:
    """Rotated aligned content tables for folds 0..4 plus the full table (index 5)."""
    tables = [F.ItemSide.from_store(store, k, cfg["vectors"], cfg["semantic_ids"]).aligned_input for k in range(5)]
    tables.append(F.ItemSide.from_store(store, None, cfg["vectors"], cfg["semantic_ids"]).aligned_input)
    return store.item_ids, torch.from_numpy(np.stack(tables))


def legacy_config(cfg: dict) -> dict:
    """The config as written before ``training.exclude_folds`` existed (resume of older runs)."""
    if cfg["training"].get("exclude_folds"):
        return cfg
    return {**cfg, "training": {k: v for k, v in cfg["training"].items() if k != "exclude_folds"}}


def select_training(data: dict, cfg: dict) -> np.ndarray:
    t = cfg["training"]
    keep = np.ones(len(data["query_id"]), dtype=bool)
    if t.get("exclude_folds"):   # cross-fitted teachers: leave fold k out, score fold k's pool with it
        keep &= ~np.isin(data["fold"], t["exclude_folds"])
    if t["data"] in ("last_prefix", "last_prefix_18k"):
        keep &= data["is_last"]
    if t["data"] == "last_prefix_18k":
        users = np.unique(data["user"])
        chosen = np.random.default_rng(cfg["seed"]).choice(users, size=min(18000, len(users)), replace=False)
        keep &= np.isin(data["user"], chosen)
    index = np.flatnonzero(keep)
    if t["data_fraction"] < 1:
        rng = np.random.default_rng(cfg["seed"] + 1)
        index = np.sort(rng.choice(index, size=max(1, int(len(index) * t["data_fraction"])), replace=False))
    return index


class Tensors:
    """Groups as model inputs (rows, features, table index, usable negatives)."""

    def __init__(self, data: dict, item_ids: np.ndarray, content: torch.Tensor, fn_cos: float, table=None):
        self.history = torch.from_numpy(to_rows(item_ids, data["history"]))
        self.candidates = torch.from_numpy(to_rows(item_ids, data["candidates"]))
        self.features = torch.from_numpy(data["features"])
        self.target = torch.from_numpy(data["target_index"].astype(np.int64))
        fold = data["fold"].astype(np.int64)
        self.table = torch.from_numpy(np.where(fold < 0, FULL_TABLE, fold) if table is None else
                                      np.full(len(fold), table))
        self.query_id = data["query_id"]
        self.raw_candidates = data["candidates"]
        valid = self.candidates > 0
        self.negatives = valid.clone()
        has = self.target >= 0
        rows = torch.nonzero(has).squeeze(1)
        if len(rows):
            self.negatives[rows, self.target[rows]] = False
            if fn_cos < 1:
                flat, n_rows = content.reshape(-1, content.shape[-1]), content.shape[1]
                for lo in range(0, len(rows), 4096):
                    r = rows[lo:lo + 4096]
                    cand = flat[self.table[r, None] * n_rows + self.candidates[r]]          # (b, C, d)
                    tgt = cand[torch.arange(len(r)), self.target[r]]
                    cos = (cand * tgt[:, None, :]).sum(-1)
                    self.negatives[r] &= ~(cos > fn_cos)
        self.protected = int((valid.sum() - self.negatives.sum() - has.sum()).item())
        self.log_q = None

    def set_sampling(self, coarse_top: int, pool_k: int, sampled=None, coarse_rank=None) -> None:
        """Each group = target + the coarse head (``coarse_top`` non-target candidates, always kept) + a
        uniform sample of the rest of the pool, kept with probability q. Which candidates were sampled:
        ``sampled`` (B, C) from the shards when stored; else the head is the ``coarse_top`` non-target
        candidates with the smallest ``coarse_rank`` (B, C; ties by stored position, as in coarse_order);
        else (coarse order = pool order) the first ``coarse_top`` non-target ones in stored order."""
        C = self.candidates.shape[1]
        valid = self.candidates > 0
        non_target = valid.clone()
        has = self.target >= 0
        non_target[has, self.target[has]] = False
        if sampled is not None:
            sampled = torch.as_tensor(np.asarray(sampled), dtype=torch.bool) & non_target
        elif coarse_rank is not None:
            key = torch.as_tensor(np.asarray(coarse_rank, dtype=np.float32)).masked_fill(~non_target, float("inf"))
            position = torch.argsort(torch.argsort(key, dim=1, stable=True), dim=1)   # rank in coarse order
            sampled = non_target & (position >= coarse_top)
        else:
            order = torch.cumsum(non_target.long(), dim=1)
            sampled = non_target & (order > coarse_top)
        kept = sampled.sum(1, keepdim=True).clamp_min(1).float()
        q = (kept / max(pool_k - 1 - coarse_top, 1)).clamp(max=1.0)
        self.log_q = torch.where(sampled, torch.log(q).expand(-1, C), torch.zeros(()))

    def __len__(self):
        return len(self.target)

    def batch(self, index, device="cpu"):
        return (self.history[index].to(device, non_blocking=True),
                self.candidates[index].to(device, non_blocking=True),
                self.features[index].to(device, non_blocking=True).float(),
                self.table[index].to(device, non_blocking=True))


def standardisation(features: np.ndarray, candidates: np.ndarray) -> tuple[torch.Tensor, torch.Tensor]:
    rows = np.arange(len(features))
    if len(rows) > 20_000:  # sample groups first: masking the whole block would copy it
        rows = np.sort(np.random.default_rng(0).choice(rows, 20_000, replace=False))
    sample = features[rows][candidates[rows] >= 0].astype(np.float64)
    return torch.from_numpy(sample.mean(0).astype(np.float32)), torch.from_numpy(sample.std(0).astype(np.float32))


def ranks_with_ties(logits: np.ndarray, raw_candidates: np.ndarray, target: np.ndarray) -> list:
    """1-based rank of the target; ties broken by ascending item id (design doc 4.1); None if missed."""
    out = []
    for b, t in enumerate(target):
        if t < 0:
            out.append(None)
            continue
        s, items = logits[b], raw_candidates[b]
        valid = items >= 0
        better = (s > s[t]) | ((s == s[t]) & (items < items[t]))
        out.append(int((better & valid).sum()) + 1)
    return out


@torch.inference_mode()
def predict(model: RankerNet, tensors: Tensors, index=None, batch: int = 64) -> np.ndarray:
    model.eval()
    device = next(model.parameters()).device
    index = np.arange(len(tensors)) if index is None else index
    parts = []
    for lo in range(0, len(index), batch):
        sel = torch.from_numpy(index[lo:lo + batch])
        logits = model(*tensors.batch(sel, device)).float().cpu()
        logits = logits.masked_fill(tensors.candidates[sel] == 0, float("-inf"))
        parts.append(logits.numpy())
    return np.concatenate(parts) if parts else np.zeros((0, tensors.candidates.shape[1]), np.float32)


def evaluate(model, val: Tensors, n_queries: int) -> dict:
    from mmrr.v3.eval import metrics

    hit = np.flatnonzero(val.target.numpy() >= 0)
    logits = predict(model, val, hit)
    ranks = ranks_with_ties(logits, val.raw_candidates[hit], val.target.numpy()[hit])
    full = ranks + [None] * (n_queries - len(ranks))
    return {"NDCG@10": metrics.ndcg(full, 10), "HR@10": metrics.hr(full, 10),
            "cond_HR@10": metrics.hr(ranks, 10), "n_hits": len(hit), "n_queries": n_queries}


def build_model(cfg: dict, n_rows: int, content: torch.Tensor, mean, std, id_init=None, meta=None) -> RankerNet:
    return RankerNet(n_rows=n_rows, content=content, mean=mean, std=std, id_init=id_init,
                     groups=meta["groups"], features=meta["features"], **cfg["model"])


def fit(cfg: dict, groups_dir: Path, output: Path, *, max_epochs_now: int | None = None,
        log=print, store=None, device: str = "cpu") -> dict:
    """Train (or resume) into ``output``; returns the training record."""

    t = cfg["training"]
    torch.set_num_threads(t["threads"])
    output.mkdir(parents=True, exist_ok=True)
    from mmrr.v3.ranker.settings import layout

    lay = layout(cfg["pool"])
    meta, train_data = load_groups(groups_dir, "train", lay=lay, feature_dtype=np.float16)
    _, val_data = load_groups(groups_dir, "val", lay=lay)
    if meta["history_len"] < cfg["model"]["history_cap"] and cfg["model"]["history_cap"] != meta["history_len"]:
        log(f"history_cap {cfg['model']['history_cap']} > prepared history {meta['history_len']}")
    if store is None:
        from mmrr.v3.items.store import ItemStore

        store = ItemStore.published()
    item_ids, content = item_tables(store, cfg)
    index = select_training(train_data, cfg)
    if len(index) < len(train_data["query_id"]):
        train_data = {k: v[index] for k, v in train_data.items()}
    train = Tensors(train_data, item_ids, content, cfg["false_negative_cos"])
    if cfg["sampling_correction"]:
        coarse_rank = None
        if "sampled" not in train_data and cfg["coarse"] == "seq" and "seq_rank_log" in lay.index:
            coarse_rank = train_data["features"][..., lay.index["seq_rank_log"]]   # older shards: rebuild the head
        elif "sampled" not in train_data and cfg["coarse"] == "prerank":
            raise ValueError("prerank-coarse groups must store the sampled mask")
        train.set_sampling(cfg["coarse_top"], cfg["pool_k"], train_data.get("sampled"), coarse_rank)
    val = Tensors(val_data, item_ids, content, 1.0)
    mean, std = standardisation(train_data["features"], train_data["candidates"])
    id_init = None
    if cfg["model"]["item_id"] == "user_model":
        from mmrr.v3.ranker.user_signals import id_initialisation

        held_out = t.get("exclude_folds") or []
        id_init = id_initialisation(item_ids, cfg["user_model_artifact"], held_out[0] if len(held_out) == 1 else None)
    torch.manual_seed(cfg["seed"])
    model = build_model(cfg, len(item_ids) + F.ROW_OFFSET, content if cfg["model"]["content_input"] else None,
                        mean, std, id_init, meta)
    model.to(device)
    optimizer = torch.optim.AdamW(model.parameters(), lr=t["lr"], weight_decay=t["weight_decay"])
    state = {"epoch": 0, "history": [], "best": None, "best_epoch": None, "bad_epochs": 0}
    last = output / "last.pt"
    if last.exists():
        blob = torch.load(last, map_location=device, weights_only=False)
        if blob["config_sha256"] not in (config_hash(cfg), config_hash(legacy_config(cfg))):
            raise ValueError(f"{last} was trained with another config")
        model.load_state_dict(blob["model"])
        optimizer.load_state_dict(blob["optimizer"])
        state = blob["state"]
        torch.set_rng_state(blob["rng"].cpu())
        log(f"resumed after epoch {state['epoch']}")
    n_val = len(val)
    log(f"train groups {len(train)} (protected false negatives {train.protected}), val queries {n_val} "
        f"({int((val.target >= 0).sum())} hits), params {sum(p.numel() for p in model.parameters()):,}")
    done_now = 0
    while state["epoch"] < t["epochs"] and state["bad_epochs"] < t["patience"]:
        if max_epochs_now is not None and done_now >= max_epochs_now:
            break
        start = time.time()
        model.train()
        generator = torch.Generator().manual_seed(cfg["seed"] * 1000 + state["epoch"])
        order = torch.randperm(len(train), generator=generator)
        total, count = 0.0, 0
        for step, lo in enumerate(range(0, len(order), t["batch_groups"])):
            sel = order[lo:lo + t["batch_groups"]]
            logits = model(*train.batch(sel, device))
            loss = group_loss(logits, train.target[sel].to(device), train.negatives[sel].to(device),
                              cfg["hardness_alpha"], None if train.log_q is None else train.log_q[sel].to(device))
            optimizer.zero_grad(set_to_none=True)
            loss.backward()
            torch.nn.utils.clip_grad_norm_(model.parameters(), 5.0)
            optimizer.step()
            total += float(loss.detach()) * len(sel)
            count += len(sel)
            if step % 50 == 0:
                log(f"epoch {state['epoch'] + 1} step {step}: loss {total / count:.4f} ({time.time() - start:.0f}s)")
        result = evaluate(model, val, n_val)
        state["epoch"] += 1
        done_now += 1
        result.update(epoch=state["epoch"], loss=total / count, seconds=time.time() - start)
        state["history"].append(result)
        improved = state["best"] is None or result["NDCG@10"] > state["best"]
        if improved:
            state.update(best=result["NDCG@10"], best_epoch=state["epoch"], bad_epochs=0)
            torch.save(checkpoint(model, cfg, meta, item_ids), output / "best.pt")
        else:
            state["bad_epochs"] += 1
        torch.save({"model": model.state_dict(), "optimizer": optimizer.state_dict(), "state": state,
                    "rng": torch.get_rng_state(), "config_sha256": config_hash(cfg)}, last)
        log(json.dumps(result))
    finished = state["epoch"] >= t["epochs"] or state["bad_epochs"] >= t["patience"]
    record = {"config": cfg, "config_sha256": config_hash(cfg), "groups_meta_sha256": sha256(groups_dir / "meta.json"),
              "n_train_groups": len(train), "protected_false_negatives": train.protected,
              "n_val_queries": n_val, "finished": finished, **state}
    contracts.save_json(output / "train_log.json", record)
    return record


def checkpoint(model: RankerNet, cfg: dict, meta: dict, item_ids: np.ndarray) -> dict:
    """Serving checkpoint: only the full content table is kept (fold tables are training-only)."""
    state = {k: v.detach().cpu() for k, v in model.state_dict().items() if k != "content"}
    blob = {"state": state, "config": cfg, "features": meta["features"], "groups": meta["groups"],
            "routes": meta["routes"], "pool_rrf": meta.get("pool_rrf"),
            "item_ids": torch.tensor(np.asarray(item_ids, dtype=np.int64)),
            "mean": model.mean.detach().cpu().clone(), "std": model.std.detach().cpu().clone()}
    if model.content is not None:
        blob["content_full"] = model.content[FULL_TABLE].detach().cpu().clone()
    return blob


def load_checkpoint(path: Path) -> tuple[RankerNet, dict]:
    blob = torch.load(path, map_location="cpu", weights_only=False)
    cfg = blob["config"]
    content = blob.get("content_full")
    n_rows = len(blob["item_ids"]) + F.ROW_OFFSET
    id_weight = blob["state"].get("id_emb.weight")
    model_cfg = dict(cfg["model"])
    if id_weight is not None:   # user-model initialisation fixes the ID width at the user model's
        model_cfg["id_dim"] = int(id_weight.shape[1])
    model = RankerNet(n_rows=n_rows, content=None if content is None else content[None], mean=blob["mean"],
                      std=blob["std"], groups=blob["groups"], features=blob["features"], **model_cfg)
    blob.setdefault("routes", ["clip", "covisit", "transition"])
    state = dict(blob["state"])
    if content is not None:
        state["content"] = content[None]
    model.load_state_dict(state)
    return model.eval(), blob
