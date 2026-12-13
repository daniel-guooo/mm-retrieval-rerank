"""Training loop for the WS4 user model: resumable, time-boxed, early-stopped on validation NDCG@10.

Layout: ``$MMRR_OUTPUT_ROOT/v3/user_model/<run_id>/{full,fold0..fold4}/``. While training, a fold
directory holds ``checkpoint.pt`` (written after every epoch); when it finishes it holds the
section 4.2 export (``model.pt``, ``config.json``, ``item_embeddings.npy``, ``item_ids.npy``,
``meta.json``) and, for the full model, validation ranks and metrics. ``meta.json`` marks completion.

Determinism: batch order, dropout and negatives are reseeded from (seed, epoch) at every epoch, so a
resumed run takes the same path as an uninterrupted one.
"""
from __future__ import annotations

import json
import math
import time
from pathlib import Path
from typing import Mapping

import numpy as np
import torch

from mmrr.artifacts import save_json, sha256
from mmrr.v3 import contracts, paths
from mmrr.v3.config import config_hash, sidecar
from mmrr.v3.eval import metrics as M
from mmrr.v3.user_model import settings
from mmrr.v3.user_model.data import (FIRST_ITEM, PAD, UNKNOWN, Catalog, ItemInputs, TrainData,
                                     history_tokens, load_catalog, load_item_inputs, prefix_batches,
                                     sequences_from_queries, window_batches)
from mmrr.v3.user_model.model import (ItemEncoder, SeqUserModel, blocked_pairs, pick_interest, sampled_bce,
                                      softmax_ce)

FORMAT = 1
PAUSED = 75  # exit code: time budget used, run the same command again to continue
FREQ_BUCKETS = (("0", 0, 0), ("1-10", 1, 10), ("11-100", 11, 100), ("101+", 101, None))
LEN_BUCKETS = (("4", 4, 4), ("5", 5, 5), ("6-10", 6, 10), (">10", 11, None))


def fold_name(fold: int | None) -> str:
    return "full" if fold is None else f"fold{fold}"


def run_dir(run_id: str) -> Path:
    return paths.stage_dir("user_model", run_id)


def id_vocabulary(freq: np.ndarray, min_freq: int) -> np.ndarray:
    rows = np.arange(len(freq))
    index = np.where(freq >= max(1, min_freq), rows, UNKNOWN)
    index[PAD], index[UNKNOWN] = PAD, UNKNOWN
    return index


def build_model(cfg: Mapping, inputs: ItemInputs, id_index: np.ndarray | None) -> SeqUserModel:
    enc = cfg["item_encoding"]
    encoder = ItemEncoder(
        inputs.catalog.n_rows, cfg["width"], use_id="id" in enc,
        id_index=torch.as_tensor(id_index) if "id" in enc else None,
        content=torch.as_tensor(inputs.content) if "content" in enc else None,
        codes=torch.as_tensor(inputs.codes) if "semantic_id" in enc else None,
        codebook_size=inputs.codebook_size)
    aux = inputs.codebook_size if ("semantic_id" in enc and cfg["aux_sid_weight"] > 0) else 0
    return SeqUserModel(encoder, width=cfg["width"], layers=cfg["layers"], heads=cfg["heads"],
                        ffn_mult=cfg["ffn_mult"], dropout=cfg["dropout"], max_len=cfg["history_len"],
                        interest_heads=cfg["interest_heads"], aux_codebook=aux,
                        normalize=cfg["score"] == "cosine")


def score_scale(cfg: Mapping) -> float:
    return 1.0 / cfg["temperature"] if cfg["score"] == "cosine" else 1.0


# ---------------------------------------------------------------- evaluation

@torch.no_grad()
def rank_targets(model: SeqUserModel, catalog: Catalog, histories, targets, history_len: int,
                 exclude_history: bool, batch_size: int = 1000) -> tuple[np.ndarray, np.ndarray]:
    """1-based full-catalog rank of each target (ties broken by item id) and each user's top-10 rows."""
    model.eval()
    table = model.encoder()
    items = model.out_table(table)[FIRST_ITEM:]
    target_index = catalog.rows(targets) - FIRST_ITEM
    ranks, top = [], []
    for lo in range(0, len(histories), batch_size):
        chunk = histories[lo:lo + batch_size]
        tokens, lengths = history_tokens(chunk, catalog, history_len)
        short, _ = model.encode(torch.as_tensor(tokens), torch.as_tensor(lengths), table)
        scores = short @ items.T
        if exclude_history:
            for row, history in enumerate(chunk):
                seen = catalog.rows(history) - FIRST_ITEM
                seen = seen[seen >= 0]
                scores[row, torch.as_tensor(seen)] = float("-inf")
        idx = torch.as_tensor(target_index[lo:lo + batch_size])
        rows = torch.arange(len(chunk))
        own = scores[rows, idx][:, None]
        position = torch.arange(scores.shape[1])[None]
        better = (scores > own) | ((scores == own) & (position < idx[:, None]))
        ranks.append((better.sum(1) + 1).numpy())
        top.append(torch.topk(scores, min(10, scores.shape[1]), dim=1).indices.numpy())
    return np.concatenate(ranks), np.concatenate(top)


def holdout_metrics(ranks: np.ndarray, top: np.ndarray, histories, targets, freq_by_item: Mapping[int, int],
                    n_items: int) -> dict:
    r = [int(x) for x in ranks]
    out = M.summarize(r, r)
    out["MRR"] = M.mrr(r)
    out["coverage@10"] = float(len(np.unique(top)) / n_items)
    freqs = np.asarray([freq_by_item.get(int(t), 0) for t in targets])
    lengths = np.asarray([len(h) for h in histories])
    groups = {}
    for name, lo, hi in FREQ_BUCKETS:
        sel = (freqs >= lo) & ((freqs <= hi) if hi is not None else True)
        sub = [x for x, s in zip(r, sel) if s]
        groups[f"freq_{name}"] = {"n": int(sel.sum()), "HR@10": M.hr(sub, 10), "NDCG@10": M.ndcg(sub, 10),
                                  "Recall@400": M.hr(sub, 400)}
    for name, lo, hi in LEN_BUCKETS:
        sel = (lengths >= lo) & ((lengths <= hi) if hi is not None else True)
        sub = [x for x, s in zip(r, sel) if s]
        groups[f"len_{name}"] = {"n": int(sel.sum()), "HR@10": M.hr(sub, 10), "NDCG@10": M.ndcg(sub, 10),
                                 "Recall@400": M.hr(sub, 400)}
    out["lowfreq_HR@10"] = groups["freq_1-10"]["HR@10"]
    out["lowfreq_Recall@400"] = groups["freq_1-10"]["Recall@400"]
    out["groups"] = groups
    return out


def latency(model: SeqUserModel, catalog: Catalog, histories, history_len: int, n: int = 200,
            seed: int = 2025, warmup: int = 5) -> dict:
    """Single-request CPU latency of encode + full-catalog scores, one thread (design doc 6.4)."""
    threads = torch.get_num_threads()
    torch.set_num_threads(1)
    try:
        model.eval()
        with torch.no_grad():
            full = model.encoder()
            table = model.out_table(full)[FIRST_ITEM:].contiguous()
        rng = np.random.default_rng(seed)
        picks = rng.choice(len(histories), size=min(n + warmup, len(histories)), replace=False)
        times = []
        for i, index in enumerate(picks):
            start = time.perf_counter()
            with torch.no_grad():
                tokens, lengths = history_tokens([histories[index]], catalog, history_len)
                short, _ = model.encode(torch.as_tensor(tokens), torch.as_tensor(lengths), full)
                scores = (short @ table.T).numpy()
                k = min(400, scores.shape[1] - 1)
                np.argpartition(-scores[0], k)[:k]
            if i >= warmup:
                times.append((time.perf_counter() - start) * 1000)
        return {"p50_ms": float(np.percentile(times, 50)), "p95_ms": float(np.percentile(times, 95)),
                "n": len(times), "threads": 1}
    finally:
        torch.set_num_threads(threads)


@torch.no_grad()
def interest_recall(model: SeqUserModel, catalog: Catalog, histories, targets, history_len: int,
                    exclude_history: bool, quota: int, seq_k: int = 300, batch_size: int = 500) -> dict:
    """Multi-interest route check (design doc 7.1): K interests x ``quota`` items each, alone and with seq top-300."""
    model.eval()
    table = model.encoder()
    items = model.out_table(table)[FIRST_ITEM:]
    target_index = catalog.rows(targets) - FIRST_ITEM
    hit_multi = hit_seq = hit_union = 0
    for lo in range(0, len(histories), batch_size):
        chunk = histories[lo:lo + batch_size]
        tokens, lengths = history_tokens(chunk, catalog, history_len)
        short, interests = model.encode(torch.as_tensor(tokens), torch.as_tensor(lengths), table)
        seq_scores = short @ items.T
        multi_scores = torch.einsum("bkd,nd->bkn", interests, items)
        if exclude_history:
            for row, history in enumerate(chunk):
                seen = catalog.rows(history) - FIRST_ITEM
                seen = torch.as_tensor(seen[seen >= 0])
                seq_scores[row, seen] = float("-inf")
                multi_scores[row, :, seen] = float("-inf")
        tgt = torch.as_tensor(target_index[lo:lo + batch_size])
        n_items = items.shape[0]
        in_multi = (torch.topk(multi_scores, min(quota, n_items), dim=-1).indices
                    == tgt[:, None, None]).flatten(1).any(1)
        in_seq = (torch.topk(seq_scores, min(seq_k, n_items), dim=-1).indices == tgt[:, None]).any(1)
        hit_multi += int(in_multi.sum())
        hit_seq += int(in_seq.sum())
        hit_union += int((in_multi | in_seq).sum())
    n = max(len(histories), 1)
    return {"multi_recall": hit_multi / n, "seq300_recall": hit_seq / n, "seq300_multi_recall": hit_union / n}


# ---------------------------------------------------------------- training

class Trainer:
    def __init__(self, cfg: Mapping, seed: int, fold: int | None, out: Path, *, threads: int = 4,
                 queries_dir: Path | None = None, clip_dir: Path | None = None, device: str = "cpu",
                 log=None, max_epochs: int | None = None):
        self.cfg, self.seed, self.fold, self.out = dict(cfg), seed, fold, Path(out)
        self.device = device
        self.log = log or (lambda message: print(message, flush=True))
        # run-time cap (not part of the config hash): fold models reuse the full model's best epoch
        self.max_epochs = cfg["max_epochs"] if max_epochs is None else min(max_epochs, cfg["max_epochs"])
        self.threads = threads
        torch.set_num_threads(threads)
        self.queries_dir = queries_dir or paths.queries_dir()
        self.catalog, catalog_hash = load_catalog(clip_dir)
        self.inputs = load_item_inputs(cfg, self.catalog, fold, clip_dir)
        train_path = self.queries_dir / "train.parquet"
        self.data: TrainData = sequences_from_queries(contracts.read_queries(train_path, "train"),
                                                      self.catalog, exclude_fold=fold)
        self.freq = self.data.frequencies(self.catalog.n_rows)
        self.id_index = id_vocabulary(self.freq, cfg["id_min_freq"])
        val = contracts.read_queries(self.queries_dir / "val.parquet", "val")
        self.val_users = val["user"].astype(str).tolist()
        self.val_ids = val["query_id"].astype(str).tolist()
        self.val_hist = [list(h)[-cfg["history_len"]:] for h in val["history"]]
        self.val_targets = val["target"].astype(int).tolist()
        self.input_hashes = {"queries/train.parquet": sha256(train_path),
                             "queries/val.parquet": sha256(self.queries_dir / "val.parquet"),
                             **catalog_hash, **self.inputs.hashes}
        self.mode = settings.train_mode(cfg)
        self.steps_per_epoch = max(1, math.ceil(self.data.n_targets / cfg["batch_targets"]))
        self.seq_tensors = [torch.as_tensor(s) for s in self.data.sequences]

    # -- pieces
    def new_model(self) -> SeqUserModel:
        torch.manual_seed(self.seed)
        return build_model(self.cfg, self.inputs, self.id_index).to(self.device)

    def optimizer(self, model):
        decay, no_decay = [], []
        for name, p in model.named_parameters():
            (no_decay if p.ndim < 2 or name.endswith("bias") or "norm" in name else decay).append(p)
        opt = torch.optim.AdamW([{"params": decay, "weight_decay": self.cfg["weight_decay"]},
                                 {"params": no_decay, "weight_decay": 0.0}], lr=self.cfg["lr"])
        warm = max(1, int(self.cfg["warmup_epochs"] * self.steps_per_epoch))
        decay = settings.get(self.cfg, "lr_decay_epochs") * self.steps_per_epoch

        def factor(step: int) -> float:
            if step + 1 < warm:
                return (step + 1) / warm
            if decay <= 0:
                return 1.0
            progress = min(1.0, (step + 1 - warm) / decay)
            return 0.05 + 0.95 * 0.5 * (1 + math.cos(math.pi * progress))

        sched = torch.optim.lr_scheduler.LambdaLR(opt, factor)
        return opt, sched

    def batches(self, epoch: int):
        rng = np.random.default_rng([self.seed, epoch])
        if self.mode == "window":
            return window_batches(self.data, self.cfg["history_len"], self.cfg["batch_targets"], rng,
                                  self.cfg["long_sequences"], settings.get(self.cfg, "window_bucket"))
        return prefix_batches(self.data, self.cfg["history_len"], self.cfg["batch_targets"], rng)

    def step_loss(self, model: SeqUserModel, batch, generator: torch.Generator) -> torch.Tensor:
        cfg = self.cfg
        tokens = torch.as_tensor(batch.tokens, device=self.device)
        targets = torch.as_tensor(batch.targets, device=self.device)
        id_keep = None
        enc = model.encoder
        if enc.use_id and cfg["id_dropout"] > 0 and (enc.use_content or enc.use_sid):
            id_keep = (torch.rand(enc.n_rows, device=self.device) >= cfg["id_dropout"]) | ~enc.has_id()
        table = enc(id_keep)
        hidden = model.hidden(tokens, table)
        sel = targets > 0
        where = sel.nonzero()
        queries, tgt = hidden[sel], targets[sel]
        out, scale = model.out_table(table), score_scale(cfg)
        blocked = None
        if cfg["mask_seen"]:
            seqs = [self.seq_tensors[u] for u in batch.users.tolist()]
            blocked = blocked_pairs(seqs, where[:, 0], tgt)
        if cfg["loss"] == "full_softmax_ce":
            loss = softmax_ce(model.head(queries), out, tgt, blocked, cfg["label_smoothing"], scale)
        else:
            loss = sampled_bce(model.head(queries), out, tgt, cfg["bce_negatives"], generator, scale)
        if model.interest is not None and not cfg["interest_detach"] and cfg["interest_weight"] > 0:
            interests = model.head(model.interest(hidden)[sel])
            chosen = pick_interest(interests, out, tgt)
            loss = loss + cfg["interest_weight"] * softmax_ce(chosen, out, tgt, blocked, scale=scale)
        if model.aux is not None:
            level0 = enc.codes[tgt, 0] - 1
            ok = level0 >= 0
            if ok.any():
                aux = torch.nn.functional.cross_entropy(model.aux(queries[ok]), level0[ok])
                loss = loss + cfg["aux_sid_weight"] * aux
        return loss

    def evaluate(self, model) -> tuple[dict, np.ndarray, np.ndarray]:
        ranks, top = rank_targets(model, self.catalog, self.val_hist, self.val_targets, self.cfg["history_len"],
                                  self.cfg["exclude_history"])
        r = [int(x) for x in ranks]
        return {"NDCG@10": M.ndcg(r, 10), "HR@10": M.hr(r, 10), "Recall@400": M.hr(r, 400)}, ranks, top

    # -- main loop
    def autocast(self):
        kind = "cuda" if str(self.device).startswith("cuda") else "cpu"
        return torch.autocast(kind, dtype=torch.bfloat16, enabled=self.cfg["bf16"])

    def needs_interest_phase(self, model) -> bool:
        return (model.interest is not None and self.cfg["interest_detach"] and self.cfg["interest_epochs"] > 0)

    def interest_optimizer(self, model):
        return torch.optim.AdamW(model.interest.parameters(), lr=self.cfg["lr"], weight_decay=0.0)

    def run(self, max_minutes: float = 9.0) -> str:
        """Train until done or out of time; returns 'done', 'paused' or 'exists'.

        Phase 'main' trains the backbone with early stopping; phase 'interest' then fits the multi-interest
        head on the frozen best backbone (when ``interest_detach``); phase 'done' exports."""
        if (self.out / "meta.json").exists():
            return "exists"
        self.out.mkdir(parents=True, exist_ok=True)
        start = time.perf_counter()
        ckpt_path = self.out / "checkpoint.pt"
        model = self.new_model()
        opt, sched = self.optimizer(model)
        iopt = self.interest_optimizer(model) if model.interest is not None else None
        state = {"phase": "main", "epoch": 0, "best_metric": -1.0, "best_epoch": 0, "bad_epochs": 0, "log": [],
                 "best_state": None, "seconds": 0.0, "interest": None}
        if ckpt_path.exists():
            ckpt = torch.load(ckpt_path, map_location=self.device, weights_only=False)
            if ckpt["config_sha256"] != config_hash(self.cfg) or ckpt["seed"] != self.seed:
                raise ValueError(f"{ckpt_path}: checkpoint belongs to another config or seed")
            model.load_state_dict(ckpt["model"])
            opt.load_state_dict(ckpt["optimizer"])
            sched.load_state_dict(ckpt["scheduler"])
            if iopt is not None and ckpt.get("interest_optimizer"):
                iopt.load_state_dict(ckpt["interest_optimizer"])
            state = ckpt["state"]
            self.log(f"[{fold_name(self.fold)}] resumed: phase {state['phase']}, epoch {state['epoch']}")
        last = 0.0

        def out_of_time() -> bool:
            return last > 0 and time.perf_counter() - start + last * 1.1 > max_minutes * 60

        while state["phase"] != "done":
            if state["phase"] == "main":
                if self.finished(state):
                    model.load_state_dict(state["best_state"])
                    if self.needs_interest_phase(model):
                        state["phase"] = "interest"
                        state["interest"] = {"epoch": 0, "best": -1.0, "best_epoch": 0, "best_state": None,
                                             "log": []}
                    else:
                        state["phase"] = "done"
                    self.save_checkpoint(ckpt_path, model, opt, sched, state, iopt)
                    continue
                if out_of_time():
                    return "paused"
                t0 = time.perf_counter()
                self.main_epoch(model, opt, sched, state)
                last = time.perf_counter() - t0
            else:
                info = state["interest"]
                if info["epoch"] >= self.cfg["interest_epochs"]:
                    model.interest.load_state_dict(info["best_state"])
                    state["best_state"] = {k: v.detach().clone() for k, v in model.state_dict().items()}
                    state["phase"] = "done"
                    continue
                if out_of_time():
                    return "paused"
                t0 = time.perf_counter()
                self.interest_epoch(model, iopt, state)
                last = time.perf_counter() - t0
            state["seconds"] += last
            self.save_checkpoint(ckpt_path, model, opt, sched, state, iopt)
        self.finalize(model, state)
        ckpt_path.unlink(missing_ok=True)
        return "done"

    def main_epoch(self, model, opt, sched, state) -> None:
        epoch = state["epoch"] + 1
        t0 = time.perf_counter()
        torch.manual_seed(self.seed * 1000 + epoch)
        generator = torch.Generator().manual_seed(self.seed * 1000 + epoch)
        model.train()
        decay = settings.get(self.cfg, "ema_decay")
        if decay > 0 and state.get("ema") is None:
            state["ema"] = {k: v.detach().clone() for k, v in model.state_dict().items()
                            if v.dtype.is_floating_point}
        ema_keys = list(state["ema"]) if decay > 0 else []
        params = model.state_dict()
        total, count = 0.0, 0
        for batch in self.batches(epoch):
            with self.autocast():
                loss = self.step_loss(model, batch, generator)
            opt.zero_grad(set_to_none=True)
            loss.backward()
            torch.nn.utils.clip_grad_norm_(model.parameters(), 5.0)
            opt.step()
            sched.step()
            if ema_keys:
                with torch.no_grad():
                    shadow = [state["ema"][k] for k in ema_keys]
                    torch._foreach_mul_(shadow, decay)
                    torch._foreach_add_(shadow, [params[k] for k in ema_keys], alpha=1 - decay)
            n = int((batch.targets > 0).sum())
            total += float(loss.detach()) * n
            count += n
        if ema_keys:
            live = {k: v.detach().clone() for k, v in model.state_dict().items()}
            model.load_state_dict({**live, **state["ema"]})
        val, _, _ = self.evaluate(model)
        improved = val["NDCG@10"] > state["best_metric"]
        if improved:
            state.update(best_metric=val["NDCG@10"], best_epoch=epoch, bad_epochs=0,
                         best_state={k: v.detach().clone() for k, v in model.state_dict().items()})
        else:
            state["bad_epochs"] += 1
        if ema_keys:
            model.load_state_dict(live)
        seconds = time.perf_counter() - t0
        state["epoch"] = epoch
        state["log"].append({"epoch": epoch, "loss": round(total / max(count, 1), 5), "targets": count,
                             **{k: round(v, 6) for k, v in val.items()}, "seconds": round(seconds, 1)})
        self.log(f"[{fold_name(self.fold)}] epoch {epoch} loss={total / max(count, 1):.4f} "
                 f"val NDCG@10={val['NDCG@10']:.5f} HR@10={val['HR@10']:.4f} R@400={val['Recall@400']:.4f}"
                 f"{' *' if improved else ''} ({seconds:.0f}s)")

    def interest_epoch(self, model, iopt, state) -> None:
        """Fit the interest head on the frozen backbone: hard-selected interest, full softmax CE."""
        info = state["interest"]
        epoch = info["epoch"] + 1
        t0 = time.perf_counter()
        torch.manual_seed(self.seed * 1000 + 500 + epoch)
        model.eval()
        model.interest.train()
        with torch.no_grad():
            table = model.encoder()
            out = model.out_table(table)
        scale = score_scale(self.cfg)
        total, count = 0.0, 0
        for batch in self.batches(100_000 + epoch):
            tokens = torch.as_tensor(batch.tokens, device=self.device)
            targets = torch.as_tensor(batch.targets, device=self.device)
            with torch.no_grad():
                hidden = model.hidden(tokens, table)
            sel = targets > 0
            where = sel.nonzero()
            tgt = targets[sel]
            blocked = None
            if self.cfg["mask_seen"]:
                blocked = blocked_pairs([self.seq_tensors[u] for u in batch.users.tolist()], where[:, 0], tgt)
            with self.autocast():
                chosen = pick_interest(model.head(model.interest(hidden)[sel]), out, tgt)
                loss = softmax_ce(chosen, out, tgt, blocked, scale=scale)
            iopt.zero_grad(set_to_none=True)
            loss.backward()
            torch.nn.utils.clip_grad_norm_(model.interest.parameters(), 5.0)
            iopt.step()
            total += float(loss.detach()) * len(tgt)
            count += len(tgt)
        val = interest_recall(model, self.catalog, self.val_hist, self.val_targets, self.cfg["history_len"],
                              self.cfg["exclude_history"], self.cfg["interest_quota"])
        metric = val["multi_recall"]
        improved = metric > info["best"]
        if improved:
            info.update(best=metric, best_epoch=epoch,
                        best_state={k: v.detach().clone() for k, v in model.interest.state_dict().items()})
        info["epoch"] = epoch
        seconds = time.perf_counter() - t0
        info["log"].append({"epoch": epoch, "loss": round(total / max(count, 1), 5),
                            **{k: round(v, 6) for k, v in val.items()}, "seconds": round(seconds, 1)})
        self.log(f"[{fold_name(self.fold)}] interest epoch {epoch} loss={total / max(count, 1):.4f} "
                 f"multi R@{model.interest.k}x{self.cfg['interest_quota']}={metric:.4f} "
                 f"seq300+multi={val['seq300_multi_recall']:.4f}{' *' if improved else ''} ({seconds:.0f}s)")

    def finished(self, state) -> bool:
        return state["epoch"] >= self.max_epochs or state["bad_epochs"] >= self.cfg["patience"]

    def save_checkpoint(self, path, model, opt, sched, state, iopt=None):
        tmp = path.with_name(path.name + ".tmp")
        torch.save({"model": model.state_dict(), "optimizer": opt.state_dict(), "scheduler": sched.state_dict(),
                    "interest_optimizer": None if iopt is None else iopt.state_dict(),
                    "state": state, "config_sha256": config_hash(self.cfg), "seed": self.seed}, tmp)
        tmp.replace(path)

    # -- export (design doc 4.2 / 6.3)
    def finalize(self, model: SeqUserModel, state: dict) -> None:
        model.load_state_dict(state["best_state"])
        model.eval()
        with torch.no_grad():
            table = model.encoder().cpu()
            output = model.out_table(table)
        enc_state = {k: v.cpu() for k, v in model.encoder.state_dict().items()}
        body = {k: v.cpu() for k, v in model.state_dict().items() if not k.startswith("encoder.")}
        arch = {"width": self.cfg["width"], "layers": self.cfg["layers"], "heads": self.cfg["heads"],
                "ffn_mult": self.cfg["ffn_mult"], "dropout": self.cfg["dropout"],
                "max_len": self.cfg["history_len"], "interest_heads": self.cfg["interest_heads"],
                "aux_codebook": 0 if model.aux is None else model.aux.out_features,
                "normalize": model.normalize}
        torch.save({"format": FORMAT, "arch": arch, "state": body, "item_table": table,
                    "encoder_state": enc_state, "n_rows": self.catalog.n_rows}, self.out / "model.pt")
        np.save(self.out / "item_ids.npy", self.catalog.item_ids)
        np.save(self.out / "item_embeddings.npy", output[FIRST_ITEM:].numpy().astype(np.float32))
        config = {"format": FORMAT, "arch": arch, "history_len": self.cfg["history_len"],
                  "exclude_history": self.cfg["exclude_history"], "item_encoding": self.cfg["item_encoding"],
                  "content_vectors": self.cfg["content_vectors"], "semantic_ids": self.cfg["semantic_ids"],
                  "id_min_freq": self.cfg["id_min_freq"], "seed": self.seed, "fold": self.fold,
                  "user_model_config": self.cfg}
        save_json(self.out / "config.json", config)
        meta = {**contracts.provenance(), **sidecar(self.cfg), "seed": self.seed, "split": "train",
                "fold": self.fold, "n_items": self.catalog.n_items, "train_mode": self.mode,
                "n_train_users": len(self.data.users), "n_train_targets": self.data.n_targets,
                "n_id_items": int((self.id_index >= FIRST_ITEM).sum()),
                "best_epoch": state["best_epoch"], "epochs_run": state["epoch"],
                "best_val_NDCG@10": state["best_metric"], "train_seconds": round(state["seconds"], 1),
                "interest": None if not state.get("interest") else
                {k: v for k, v in state["interest"].items() if k != "best_state"},
                "max_epochs": self.max_epochs, "threads": self.threads, "torch": torch.__version__,
                "log": state["log"],
                "input_sha256": self.input_hashes}
        if self.fold is None:
            meta["val"] = self.write_holdout(model)
        meta["sha256"] = {name: sha256(self.out / name) for name in
                          ("model.pt", "config.json", "item_ids.npy", "item_embeddings.npy")}
        save_json(self.out / "meta.json", meta)

    def write_holdout(self, model) -> dict:
        freq_by_item = {int(item): int(self.freq[row]) for item, row in
                        zip(self.catalog.item_ids, range(FIRST_ITEM, self.catalog.n_rows))}
        ranks, top = rank_targets(model, self.catalog, self.val_hist, self.val_targets, self.cfg["history_len"],
                                  self.cfg["exclude_history"])
        rows = [{"query_id": q, "user": u, "target": t, "rank": int(r)}
                for q, u, t, r in zip(self.val_ids, self.val_users, self.val_targets, ranks)]
        for row in rows:
            contracts.validate_rank_row(row)
        contracts.write_rows(self.out / "ranks_val.jsonl", rows)
        result = holdout_metrics(ranks, top, self.val_hist, self.val_targets, freq_by_item, self.catalog.n_items)
        short_path = self.queries_dir / "val_h5.parquet"
        if short_path.exists() and self.cfg["history_len"] > 5:
            short = contracts.read_queries(short_path, "val", 5)
            hist5 = [list(h) for h in short["history"]]
            r5, t5 = rank_targets(model, self.catalog, hist5, short["target"].astype(int).tolist(), 5,
                                  self.cfg["exclude_history"])
            result["history5_input"] = {k: v for k, v in holdout_metrics(
                r5, t5, hist5, short["target"].tolist(), freq_by_item, self.catalog.n_items).items() if k != "groups"}
        result["interest_routes"] = interest_recall(model, self.catalog, self.val_hist, self.val_targets,
                                                    self.cfg["history_len"], self.cfg["exclude_history"],
                                                    self.cfg["interest_quota"])
        result["latency"] = latency(model, self.catalog, self.val_hist, self.cfg["history_len"])
        result["p95_ms"] = result["latency"]["p95_ms"]
        save_json(self.out / "metrics_val.json", result)
        return {k: v for k, v in result.items() if k != "groups"}


def write_run_config(directory: Path, cfg: Mapping, seed: int) -> None:
    """Pin the config of a run on first use; later calls (resume, other folds) must match it."""
    path = directory / "run_config.json"
    record = {"config": dict(cfg), "config_sha256": config_hash(cfg), "seed": seed}
    if path.exists():
        existing = json.loads(path.read_text(encoding="utf-8"))
        if existing["config_sha256"] != record["config_sha256"] or existing["seed"] != seed:
            raise ValueError(f"{path}: run already exists with another config or seed; use a new run id")
        return
    directory.mkdir(parents=True, exist_ok=True)
    save_json(path, record)
