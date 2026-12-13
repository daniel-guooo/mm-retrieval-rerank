"""WS4 user model with an optional relative time bias, trainable from scratch and fine-tunable by day.

The backbone is the WS4 causal Transformer (``mmrr.v3.user_model.model``): item table = ID + projected
CLIP content, cosine scoring with a temperature, full-catalog softmax CE with the user's other watched
items removed from the denominator, EMA weights. ``time_bias`` adds an HSTU / TiSASRec-style learned
bias per head on log2 buckets of the gap in minutes between two history items (history times only, so
nothing about the request time leaks in).

Streaming support:
- ``grow_vocabulary`` gives an ID row to every item whose cumulative count reaches ``id_min_freq``
  (initialised with the shared UNKNOWN row, so the item's vector does not jump);
- ``finetune`` runs one pass over a day's queries (history -> target) with a fresh AdamW.
"""
from __future__ import annotations

import math
import time
from typing import Callable, Mapping

import numpy as np
import torch
from torch import nn

from mmrr.v3.user_model.data import FIRST_ITEM, PAD, UNKNOWN, Catalog, ItemInputs
from mmrr.v3.user_model.model import ItemEncoder, SeqUserModel, blocked_pairs, softmax_ce
from mmrr.v3.user_model.train import id_vocabulary

MINUTE_MS = 60_000


def time_buckets(times: torch.Tensor, n_buckets: int) -> torch.Tensor:
    """times (B, T) ms -> (B, T, T) bucket of |t_q - t_k| in minutes: floor(log2(1 + minutes))."""
    gap = (times[:, :, None] - times[:, None, :]).abs().double() / MINUTE_MS
    return torch.floor(torch.log2(1.0 + gap)).clamp(max=n_buckets - 1).long()


class TimeAwareUserModel(SeqUserModel):
    def __init__(self, encoder: ItemEncoder, *, width: int, layers: int, heads: int, ffn_mult: int,
                 dropout: float, max_len: int, time_bias: bool, n_time_buckets: int, normalize: bool = True):
        super().__init__(encoder, width=width, layers=layers, heads=heads, ffn_mult=ffn_mult, dropout=dropout,
                         max_len=max_len, interest_heads=0, aux_codebook=0, normalize=normalize)
        self.n_heads = heads
        self.n_time_buckets = n_time_buckets
        self.rel_time = nn.Embedding(n_time_buckets, heads) if time_bias else None
        if self.rel_time is not None:
            nn.init.zeros_(self.rel_time.weight)

    def hidden(self, tokens: torch.Tensor, table: torch.Tensor, times: torch.Tensor | None = None) -> torch.Tensor:
        if self.rel_time is None or times is None:
            return super().hidden(tokens, table)
        b, t = tokens.shape
        x = self.emb_dropout(table[tokens] + self.pos.weight[:t][None])
        bias = self.rel_time(time_buckets(times, self.n_time_buckets)).permute(0, 3, 1, 2)   # (B, H, T, T)
        causal = torch.triu(torch.full((t, t), float("-inf"), device=tokens.device), diagonal=1)
        mask = (bias + causal).reshape(b * self.n_heads, t, t)
        # explicit layer loop: the fused inference path of nn.TransformerEncoder returns NaN with 3-D masks
        for layer in self.blocks.layers:
            x = x + layer._sa_block(layer.norm1(x), mask.to(x.dtype) if x.dtype != mask.dtype else mask, None)
            x = x + layer._ff_block(layer.norm2(x))
        return self.final_norm(x)

    @torch.no_grad()
    def encode_short(self, tokens, lengths, table, times=None) -> torch.Tensor:
        h = self.hidden(tokens, table, times)
        rows = torch.arange(len(tokens), device=tokens.device)
        return self.head(h[rows, (lengths - 1).clamp(min=0)])


def pad_rows(rows: list[np.ndarray], width: int, fill: int = 0) -> np.ndarray:
    out = np.full((len(rows), width), fill, dtype=np.int64)
    for i, r in enumerate(rows):
        out[i, :len(r)] = r
    return out


def history_inputs(histories, times, catalog: Catalog, history_len: int):
    """Raw-ID histories (+ times) -> right-padded rows, times and lengths; empty -> [UNKNOWN]."""
    rows, stamps = [], []
    for history, ts in zip(histories, times):
        h, t = list(history)[-history_len:], list(ts)[-history_len:]
        if h:
            rows.append(catalog.rows(h))
            stamps.append(np.asarray(t, dtype=np.int64))
        else:
            rows.append(np.asarray([UNKNOWN], dtype=np.int64))
            stamps.append(np.zeros(1, dtype=np.int64))
    lengths = np.asarray([len(r) for r in rows], dtype=np.int64)
    width = int(lengths.max()) if len(rows) else 1
    return pad_rows(rows, width), pad_rows(stamps, width), lengths


def window_batches(sequences, times, history_len: int, batch_targets: int, rng: np.random.Generator):
    """Causal windows (up to history_len + 1 items) over whole user sequences, every position a target.
    Yields (tokens, targets, times, owner index) with right padding; length-bucketed like WS4."""
    span = history_len + 1
    windows = []
    for index, (seq, ts) in enumerate(zip(sequences, times)):
        if len(seq) < 2:
            continue
        if len(seq) > span:
            start = int(rng.integers(0, len(seq) - span + 1))
            seq, ts = seq[start:start + span], ts[start:start + span]
        windows.append((index, seq, ts))
    order = rng.permutation(len(windows))
    chunk = max(1, batch_targets // 4) * 50
    batches = []
    for lo in range(0, len(order), chunk):
        part = sorted(order[lo:lo + chunk].tolist(), key=lambda i: (len(windows[i][1]), i))
        current, count = [], 0
        for i in part:
            current.append(i)
            count += len(windows[i][1]) - 1
            if count >= batch_targets:
                batches.append(current)
                current, count = [], 0
        if current:
            batches.append(current)
    for b in rng.permutation(len(batches)).tolist():
        members = [windows[i] for i in batches[b]]
        width = max(len(m[1]) for m in members) - 1
        yield (pad_rows([m[1][:-1] for m in members], width), pad_rows([m[1][1:] for m in members], width),
               pad_rows([m[2][:-1] for m in members], width), np.asarray([m[0] for m in members]))


class StreamUserModel:
    """Holds the item vocabulary state and the model; trains, fine-tunes and scores."""

    def __init__(self, cfg: Mapping, inputs: ItemInputs, seed: int, device: str = "cpu"):
        self.cfg, self.inputs, self.seed, self.device = dict(cfg), inputs, seed, device
        self.catalog = inputs.catalog
        self.freq = np.zeros(self.catalog.n_rows, dtype=np.int64)
        torch.manual_seed(seed)
        id_index = id_vocabulary(self.freq, cfg["id_min_freq"])
        enc = cfg["item_encoding"]
        encoder = ItemEncoder(self.catalog.n_rows, cfg["width"], use_id="id" in enc,
                              id_index=torch.as_tensor(id_index) if "id" in enc else None,
                              content=torch.as_tensor(inputs.content) if "content" in enc else None,
                              codes=None, codebook_size=0)
        self.model = TimeAwareUserModel(encoder, width=cfg["width"], layers=cfg["layers"], heads=cfg["heads"],
                                        ffn_mult=cfg["ffn_mult"], dropout=cfg["dropout"],
                                        max_len=cfg["history_len"], time_bias=cfg["time_bias"],
                                        n_time_buckets=cfg["time_buckets"]).to(device)
        self.scale = 1.0 / cfg["temperature"]

    # ---------------------------------------------------------------- vocabulary
    def count(self, items) -> None:
        rows = self.catalog.rows(np.asarray(items, dtype=np.int64))
        np.add.at(self.freq, rows, 1)
        self.freq[:FIRST_ITEM] = 0

    def grow_vocabulary(self) -> int:
        """Give an ID row to items that reached id_min_freq; returns how many rows were added."""
        enc = self.model.encoder
        if not enc.use_id:
            return 0
        new_index = torch.as_tensor(id_vocabulary(self.freq, self.cfg["id_min_freq"]), device=self.device)
        added = (new_index >= FIRST_ITEM) & (enc.id_index < FIRST_ITEM)
        if added.any():
            with torch.no_grad():   # start from the shared UNKNOWN row: the item's vector does not jump
                enc.id_emb.weight[new_index[added]] = enc.id_emb.weight[UNKNOWN].clone()
            enc.id_index.copy_(new_index)
        return int(added.sum())

    # ---------------------------------------------------------------- losses
    def _loss(self, tokens, targets, times, blocked_seqs) -> torch.Tensor:
        cfg, model, enc = self.cfg, self.model, self.model.encoder
        id_keep = None
        if enc.use_id and cfg["id_dropout"] > 0 and enc.use_content:
            id_keep = (torch.rand(enc.n_rows, device=self.device) >= cfg["id_dropout"]) | ~enc.has_id()
        table = enc(id_keep)
        hidden = model.hidden(tokens, table, times)
        sel = targets > 0
        where = sel.nonzero()
        tgt = targets[sel]
        blocked = blocked_pairs(blocked_seqs, where[:, 0], tgt) if cfg["mask_seen"] else None
        return softmax_ce(model.head(hidden[sel]), model.out_table(table), tgt, blocked, scale=self.scale)

    def _autocast(self):
        kind = "cuda" if str(self.device).startswith("cuda") else "cpu"
        return torch.autocast(kind, dtype=torch.bfloat16, enabled=self.cfg["bf16"])

    def _optimizer(self, lr: float, steps_per_epoch: int, warmup_epochs: float, decay_epochs: int):
        decay, no_decay = [], []
        for name, p in self.model.named_parameters():
            (no_decay if p.ndim < 2 or name.endswith("bias") or "norm" in name or "rel_time" in name
             else decay).append(p)
        opt = torch.optim.AdamW([{"params": decay, "weight_decay": self.cfg["weight_decay"]},
                                 {"params": no_decay, "weight_decay": 0.0}], lr=lr)
        warm = max(1, int(warmup_epochs * steps_per_epoch))
        total_decay = decay_epochs * steps_per_epoch

        def factor(step: int) -> float:
            if step + 1 < warm:
                return (step + 1) / warm
            if total_decay <= 0:
                return 1.0
            progress = min(1.0, (step + 1 - warm) / total_decay)
            return 0.05 + 0.95 * 0.5 * (1 + math.cos(math.pi * progress))

        return opt, torch.optim.lr_scheduler.LambdaLR(opt, factor)

    # ---------------------------------------------------------------- training from scratch
    def fit(self, sequences, times, *, max_epochs: int, evaluate: Callable[[], float] | None = None,
            patience: int = 0, checkpoint=None, max_minutes: float = 1e9, log=print) -> dict:
        """Window training on raw-ID sequences (+ times). Early-stops on ``evaluate()`` (higher is better)
        when given, else trains exactly ``max_epochs``. Resumable through ``checkpoint`` (a Path)."""
        cfg = self.cfg
        rows = [self.catalog.rows(s) for s in sequences]
        stamps = [np.asarray(t, dtype=np.int64) for t in times]
        seq_tensors = [torch.as_tensor(r) for r in rows]
        n_targets = sum(max(0, len(r) - 1) for r in rows)
        steps = max(1, math.ceil(n_targets / cfg["batch_targets"]))
        opt, sched = self._optimizer(cfg["lr"], steps, cfg["warmup_epochs"], cfg["lr_decay_epochs"])
        state = {"epoch": 0, "best": -1.0, "best_epoch": 0, "bad": 0, "log": [], "best_state": None, "ema": None,
                 "seconds": 0.0}
        if checkpoint is not None and checkpoint.exists():
            ck = torch.load(checkpoint, map_location=self.device, weights_only=False)
            self.model.load_state_dict(ck["model"])
            opt.load_state_dict(ck["optimizer"])
            sched.load_state_dict(ck["scheduler"])
            state = ck["state"]
            log(f"resumed at epoch {state['epoch']}")
        start = time.perf_counter()
        last = 0.0
        while state["epoch"] < max_epochs and not (evaluate is not None and patience and state["bad"] >= patience):
            if last and time.perf_counter() - start + 1.1 * last > max_minutes * 60:
                return {**state, "status": "paused"}
            t0 = time.perf_counter()
            epoch = state["epoch"] + 1
            torch.manual_seed(self.seed * 1000 + epoch)
            rng = np.random.default_rng([self.seed, epoch])
            self.model.train()
            decay = cfg["ema_decay"]
            if decay > 0 and state["ema"] is None:
                state["ema"] = {k: v.detach().clone() for k, v in self.model.state_dict().items()
                                if v.dtype.is_floating_point}
            params = self.model.state_dict()
            keys = list(state["ema"]) if decay > 0 else []
            total = count = 0
            for tokens, targets, tms, owners in window_batches(rows, stamps, cfg["history_len"],
                                                                cfg["batch_targets"], rng):
                tok = torch.as_tensor(tokens, device=self.device)
                tgt = torch.as_tensor(targets, device=self.device)
                tim = torch.as_tensor(tms, device=self.device)
                with self._autocast():
                    loss = self._loss(tok, tgt, tim, [seq_tensors[i] for i in owners.tolist()])
                opt.zero_grad(set_to_none=True)
                loss.backward()
                torch.nn.utils.clip_grad_norm_(self.model.parameters(), 5.0)
                opt.step()
                sched.step()
                if keys:
                    with torch.no_grad():
                        shadow = [state["ema"][k] for k in keys]
                        torch._foreach_mul_(shadow, decay)
                        torch._foreach_add_(shadow, [params[k] for k in keys], alpha=1 - decay)
                n = int((targets > 0).sum())
                total += float(loss.detach()) * n
                count += n
            live = {k: v.detach().clone() for k, v in self.model.state_dict().items()}
            if keys:
                self.model.load_state_dict({**live, **state["ema"]})
            metric = evaluate() if evaluate is not None else float(epoch)
            if metric > state["best"]:
                state.update(best=metric, best_epoch=epoch, bad=0,
                             best_state={k: v.detach().clone() for k, v in self.model.state_dict().items()})
            else:
                state["bad"] += 1
            self.model.load_state_dict(live)
            last = time.perf_counter() - t0
            state["epoch"] = epoch
            state["seconds"] += last
            state["log"].append({"epoch": epoch, "loss": round(total / max(count, 1), 5),
                                 "metric": round(float(metric), 6), "seconds": round(last, 1)})
            log(f"epoch {epoch} loss={total / max(count, 1):.4f} metric={metric:.5f} ({last:.0f}s)")
            if checkpoint is not None:
                tmp = checkpoint.with_name(checkpoint.name + ".tmp")
                torch.save({"model": self.model.state_dict(), "optimizer": opt.state_dict(),
                            "scheduler": sched.state_dict(), "state": state}, tmp)
                tmp.replace(checkpoint)
        self.model.load_state_dict(state["best_state"])
        return {**state, "status": "done"}

    # ---------------------------------------------------------------- daily fine-tuning
    def finetune(self, histories, history_times, targets, *, lr: float, epochs: int, batch_size: int,
                 seed: int) -> float:
        """Prefix fine-tuning on (history -> target) pairs; the user's history is masked from the softmax."""
        if not len(targets):
            return 0.0
        hist_len = self.cfg["history_len"]
        opt, _ = self._optimizer(lr, 1, 0.0, 0)
        rng = np.random.default_rng(seed)
        torch.manual_seed(seed)
        self.model.train()
        tgt_rows = self.catalog.rows(np.asarray(targets, dtype=np.int64))
        total = 0.0
        for _ in range(epochs):
            order = rng.permutation(len(targets))
            for lo in range(0, len(order), batch_size):
                pick = order[lo:lo + batch_size]
                tokens, tms, lengths = history_inputs([histories[i] for i in pick], [history_times[i] for i in pick],
                                                      self.catalog, hist_len)
                target_grid = np.zeros_like(tokens)
                target_grid[np.arange(len(pick)), lengths - 1] = tgt_rows[pick]
                blocked = [torch.as_tensor(tokens[r, :lengths[r]]) for r in range(len(pick))]
                with self._autocast():
                    loss = self._loss(torch.as_tensor(tokens, device=self.device),
                                      torch.as_tensor(target_grid, device=self.device),
                                      torch.as_tensor(tms, device=self.device), blocked)
                opt.zero_grad(set_to_none=True)
                loss.backward()
                torch.nn.utils.clip_grad_norm_(self.model.parameters(), 5.0)
                opt.step()
                total += float(loss.detach()) * len(pick)
        return total / max(len(targets) * epochs, 1)

    # ---------------------------------------------------------------- scoring
    @torch.no_grad()
    def score(self, histories, history_times, batch_size: int = 1000):
        """Yields (lo, scores (b, N) float32 tensor) of cosine / temperature logits over the catalog."""
        self.model.eval()
        table = self.model.encoder()
        items = self.model.out_table(table)[FIRST_ITEM:]
        for lo in range(0, len(histories), batch_size):
            tokens, tms, lengths = history_inputs(histories[lo:lo + batch_size], history_times[lo:lo + batch_size],
                                                  self.catalog, self.cfg["history_len"])
            short = self.model.encode_short(torch.as_tensor(tokens, device=self.device),
                                            torch.as_tensor(lengths, device=self.device), table,
                                            torch.as_tensor(tms, device=self.device))
            yield lo, (short @ items.T).float() * self.scale

    def state_dict(self) -> dict:
        return {"model": {k: v.detach().clone() for k, v in self.model.state_dict().items()},
                "freq": self.freq.copy()}

    def load_state(self, state: Mapping) -> None:
        self.model.load_state_dict(state["model"])
        self.freq = np.asarray(state["freq"]).copy()


__all__ = ["TimeAwareUserModel", "StreamUserModel", "time_buckets", "history_inputs", "window_batches", "PAD"]
