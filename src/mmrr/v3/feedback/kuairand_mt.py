"""Protocol C multi-task ranking on KuaiRand-Pure (design doc 10.2): features, models, training, prediction.

Rows: impressions of ``queries.parquet`` / ``labels.parquet`` (WS1). Training rows are the standard
logs (``train_period = pre_eval``: 4/09-4/21 only, strictly before the random-exposure dates; ``all``
also keeps the concurrent 4/22-5/08 standard logs as a control). Validation / test rows are the
random-exposure logs before / from 5/03.

Features (all known at request time): user id and the 26 user profile fields; video id, author, type,
upload type, visibility, music type, first tag, duration bucket and age since upload; context tab and
hour; the user's last ``history_len`` clicked videos strictly before the impression (target attention
+ mean pooling, DIN style).

Tasks: click, long_view, like, hate (BCE) and watch = D2Q within-duration-bucket percentile of the
play time (BCE on the soft percentile). Duration buckets and percentiles are refitted on the chosen
training rows, so nothing from the evaluation period enters them. A predicted percentile maps back to
milliseconds through the bucket's training quantiles (for XAUC across buckets).

Backbones: ``shared_bottom`` (one MLP, task towers), ``mmoe`` (``experts`` MLP experts, a softmax gate
per task) and ``ple`` (one CGC extraction layer: one task-specific expert per task + ``shared_experts``
shared experts, a gate per task over its own and the shared experts). ``rankmixer`` is the WS6 control:
WS6's RankMixer blocks (``mmrr.v3.ranker.model.RankMixerBlock``, width / blocks / FFN multiplier read from
``configs/v3/ranker.json``) over 8 feature-group tokens, mean-pooled into the task towers.
"""
from __future__ import annotations

import time
from dataclasses import dataclass
from pathlib import Path
from typing import Mapping

import numpy as np
import pandas as pd
import torch
from torch import nn
from torch.nn import functional as F

from mmrr.artifacts import sha256
from mmrr.v3 import paths
from mmrr.v3.data import kuairand as K
from mmrr.v3.feedback import kr_metrics as KM

USER_FIELDS = (["user_active_degree", "is_lowactive_period", "is_live_streamer", "is_video_author",
                "follow_user_num_range", "fans_user_num_range", "friend_user_num_range", "register_days_range"]
               + [f"onehot_feat{i}" for i in range(18)])
ITEM_FIELDS = ["author_id", "video_type", "upload_type", "visible_status", "music_type", "tag_first"]
ROW_FIELDS = ["tab", "hour", "age_bucket", "duration_bucket"]
BINARY_TASKS = ("click", "long_view", "like", "hate")


def _codes(values) -> tuple[np.ndarray, int]:
    """Categorical values -> 1..C (0 = missing)."""
    series = pd.Series(values).astype("string")
    codes, uniques = pd.factorize(series, sort=True)
    return (codes + 1).astype(np.int64), len(uniques) + 1


@dataclass
class Prepared:
    rows: dict[str, dict[str, np.ndarray]]    # split -> arrays (user, item, row fields, hist, labels, ids)
    user_table: np.ndarray                     # (n_users + 1, n_user_fields) codes
    item_table: np.ndarray                     # (n_item_rows, n_item_fields) codes
    user_cards: list[int]
    item_cards: list[int]
    row_cards: list[int]
    n_users: int
    n_item_rows: int
    bucket_quantiles: list[np.ndarray]         # per duration bucket, sorted training play times (ms)
    duration_edges: np.ndarray
    info: dict


def prepare(directory: Path, cfg: Mapping) -> Prepared:
    directory = Path(directory)
    queries, labels, meta = K.read(directory)
    items = pd.read_parquet(directory / "items.parquet")
    users = pd.read_parquet(directory / "users.parquet")
    sequences = K.load_click_sequences(directory)
    hist_len = cfg["history_len"]

    train = (queries["split"] == "train").to_numpy()
    if cfg["train_period"] == "pre_eval":
        train &= (queries["period"] == "pre_eval").to_numpy()
    splits = {"train": train, "val": (queries["split"] == "val").to_numpy(),
              "test": (queries["split"] == "test").to_numpy()}

    # D2Q duration buckets / within-bucket percentiles from the chosen training rows only
    duration = labels["duration_ms"].to_numpy(np.float64)
    play = labels["play_time_ms"].to_numpy(np.float64)
    edges = K.duration_edges(duration[train], 10)
    buckets = K.bucketize(duration, edges)
    watch = K.watch_percentile(play, buckets, train)
    quantiles = [np.sort(play[train & (buckets == b)]) for b in range(len(edges) - 1)]

    user_ids = users["user_id"].to_numpy(np.int64)
    user_index = {int(u): i + 1 for i, u in enumerate(user_ids)}
    user_cols, user_cards = [], []
    for field in USER_FIELDS:
        codes, card = _codes(users[field])
        user_cols.append(codes)
        user_cards.append(card)
    user_table = np.vstack([np.zeros((1, len(USER_FIELDS)), np.int64), np.stack(user_cols, 1)])

    items = items.sort_values("item_id").reset_index(drop=True)
    item_row = dict(zip(items["item_id"].astype(int), items["row"].astype(int)))
    n_item_rows = int(items["row"].max()) + 1
    items["tag_first"] = items["tag"].astype("string").str.split(",").str[0]
    item_cols, item_cards = [], []
    for field in ITEM_FIELDS:
        codes, card = _codes(items[field])
        item_cols.append(codes)
        item_cards.append(card)
    item_table = np.zeros((n_item_rows, len(ITEM_FIELDS)), np.int64)
    item_table[items["row"].to_numpy()] = np.stack(item_cols, 1)
    upload = pd.to_datetime(items["upload_dt"], errors="coerce")
    upload_day = dict(zip(items["item_id"].astype(int),
                          ((upload - pd.Timestamp("2022-01-01")).dt.days).fillna(-10_000).astype(int)))

    row_lookup = np.zeros(int(items["item_id"].max()) + 1, np.int64)
    row_lookup[items["item_id"].to_numpy()] = items["row"].to_numpy()
    rows = {}
    for split, mask in splits.items():
        q = queries[mask]
        lab = labels[mask]
        targets = q["target"].to_numpy(np.int64)
        dates = pd.to_datetime(q["date"].astype(str), format="%Y%m%d")
        day = (dates - pd.Timestamp("2022-01-01")).dt.days.to_numpy()
        age = day - np.asarray([upload_day.get(int(t), -10_000) for t in targets])
        age_bucket = np.where(age < -1000, 0, np.clip(np.floor(np.log2(np.maximum(age, 0) + 1)) + 1, 1, 15)).astype(
            np.int64)
        hist = K.histories(sequences, q["user"].tolist(), q["prefix_end"].to_numpy(), hist_len)
        matrix = np.zeros((len(q), hist_len), np.int32)
        for i, h in enumerate(hist):
            if h:
                matrix[i, -len(h):] = row_lookup[np.asarray(h, dtype=np.int64)]
        b = buckets[mask]
        rows[split] = {
            "query_id": q["query_id"].astype(str).to_numpy(), "user_raw": q["user"].astype(str).to_numpy(),
            "item_raw": targets, "date": q["date"].to_numpy(),
            "user": np.asarray([user_index.get(int(u), 0) for u in q["user"]], np.int64),
            "item": row_lookup[targets],
            "tab": np.clip(q["tab"].to_numpy(np.int64) + 1, 0, 32),
            "hour": (q["hourmin"].to_numpy(np.int64) // 100) % 24 + 1,
            "age_bucket": age_bucket, "duration_bucket": np.where(b >= 0, b + 1, 0).astype(np.int64),
            "hist": matrix,
            **{t: lab[t].to_numpy(np.float32) for t in BINARY_TASKS},
            "watch": watch[mask].astype(np.float32),
            "play_time_ms": play[mask], "duration_ms": duration[mask],
        }
    info = {"n_rows": {s: int(m.sum()) for s, m in splits.items()}, "train_period": cfg["train_period"],
            "history_len": hist_len, "duration_edges_ms": [float(e) for e in edges],
            "input_sha256": {f"kuairand/{n}": sha256(directory / n) for n in
                             ("queries.parquet", "labels.parquet", "click_sequences.parquet", "items.parquet",
                              "users.parquet")},
            "positive_rate": {s: {t: float(rows[s][t].mean()) for t in BINARY_TASKS} for s in rows}}
    return Prepared(rows, user_table, item_table, user_cards, item_cards, [33, 25, 16, 12], len(user_ids),
                    n_item_rows, quantiles, edges, info)


# ---------------------------------------------------------------- model

def mlp(sizes: list[int], dropout: float, last_activation: bool = True) -> nn.Sequential:
    layers = []
    for i, (a, b) in enumerate(zip(sizes, sizes[1:])):
        layers.append(nn.Linear(a, b))
        if last_activation or i < len(sizes) - 2:
            layers += [nn.ReLU(), nn.Dropout(dropout)]
    return nn.Sequential(*layers)


def ws6_mixer_settings() -> dict:
    """Width / blocks / FFN multiplier of WS6's ranker (configs/v3/ranker.json), for the ``rankmixer`` control."""
    import json
    path = paths.CONFIG_DIR / "ranker.json"
    model = json.loads(path.read_text(encoding="utf-8")).get("model", {}) if path.exists() else {}
    return {"width": int(model.get("width", 64)), "blocks": int(model.get("blocks", 2)),
            "ffn_mult": int(model.get("ffn_mult", 2))}


# token groups of the rankmixer control: (name, number of d-wide field embeddings)
# (in the order of ``MultiTaskRanker.features``)
MIXER_TOKENS = (("user_id", 1), ("item_id", 1), ("user_profile", 8), ("user_onehot", 18), ("item_fields", 6),
                ("context", 4), ("target_attention", 1), ("history_mean", 1))


class MultiTaskRanker(nn.Module):
    def __init__(self, prep: Prepared, cfg: Mapping):
        super().__init__()
        d = cfg["emb_dim"]
        self.tasks = list(cfg["tasks"])
        self.arch = cfg["arch"]
        self.register_buffer("user_table", torch.as_tensor(prep.user_table), persistent=True)
        self.register_buffer("item_table", torch.as_tensor(prep.item_table), persistent=True)
        self.user_emb = nn.Embedding(prep.n_users + 1, d)
        self.item_emb = nn.Embedding(prep.n_item_rows, d, padding_idx=0)
        self.user_fields = nn.ModuleList(nn.Embedding(c + 1, d) for c in prep.user_cards)
        self.item_fields = nn.ModuleList(nn.Embedding(c + 1, d) for c in prep.item_cards)
        self.row_fields = nn.ModuleList(nn.Embedding(c + 1, d) for c in prep.row_cards)
        self.attention = mlp([4 * d, 32, 1], 0.0, last_activation=False)
        n_fields = 2 + len(prep.user_cards) + len(prep.item_cards) + len(prep.row_cards) + 2
        width = n_fields * d
        hidden = list(cfg["expert_hidden"])
        drop = cfg["dropout"]
        out = hidden[-1]
        if self.arch == "shared_bottom":
            self.bottom = mlp([width] + hidden, drop)
        elif self.arch == "rankmixer":
            from mmrr.v3.ranker.model import RankMixerBlock
            mix = ws6_mixer_settings()
            sizes = [n for _, n in MIXER_TOKENS]
            if sum(sizes) != n_fields:
                raise ValueError(f"rankmixer tokens cover {sum(sizes)} fields, the model has {n_fields}")
            self.token_sizes = [n * d for n in sizes]
            self.token_proj = nn.ModuleList(nn.Linear(n, mix["width"]) for n in self.token_sizes)
            self.blocks = nn.ModuleList(RankMixerBlock(len(sizes), mix["width"], mix["ffn_mult"], 0.0)
                                        for _ in range(mix["blocks"]))
            self.pool_drop = nn.Dropout(drop)
            out = mix["width"]
        elif self.arch == "mmoe":
            self.experts = nn.ModuleList(mlp([width] + hidden, drop) for _ in range(cfg["experts"]))
            self.gates = nn.ModuleList(nn.Linear(width, cfg["experts"]) for _ in self.tasks)
        else:  # ple: one CGC layer
            self.specific = nn.ModuleList(mlp([width] + hidden, drop) for _ in self.tasks)
            self.shared = nn.ModuleList(mlp([width] + hidden, drop) for _ in range(cfg["shared_experts"]))
            self.gates = nn.ModuleList(nn.Linear(width, 1 + cfg["shared_experts"]) for _ in self.tasks)
        self.towers = nn.ModuleList(mlp([out] + list(cfg["tower_hidden"]) + [1], drop, last_activation=False)
                                    for _ in self.tasks)
        for emb in [self.user_emb, self.item_emb, *self.user_fields, *self.item_fields, *self.row_fields]:
            nn.init.normal_(emb.weight, std=0.01)

    def features(self, batch: Mapping[str, torch.Tensor]) -> torch.Tensor:
        user, item, hist = batch["user"], batch["item"], batch["hist"]
        target = self.item_emb(item)
        parts = [self.user_emb(user), target]
        ucat = self.user_table[user]
        parts += [emb(ucat[:, i]) for i, emb in enumerate(self.user_fields)]
        icat = self.item_table[item]
        parts += [emb(icat[:, i]) for i, emb in enumerate(self.item_fields)]
        parts += [emb(batch[name]) for name, emb in zip(ROW_FIELDS, self.row_fields)]
        h = self.item_emb(hist)                                              # (B, H, d)
        valid = hist > 0
        t = target[:, None, :].expand_as(h)
        logits = self.attention(torch.cat([h, t, h - t, h * t], -1)).squeeze(-1)
        logits = logits.masked_fill(~valid, float("-inf"))
        weights = torch.softmax(logits, -1).nan_to_num(0.0)                  # empty history -> zeros
        parts.append((weights[..., None] * h).sum(1))
        count = valid.sum(1, keepdim=True).clamp(min=1)
        parts.append((h * valid[..., None]).sum(1) / count)
        return torch.cat(parts, -1)

    def forward(self, batch: Mapping[str, torch.Tensor]) -> dict[str, torch.Tensor]:
        x = self.features(batch)
        if self.arch == "shared_bottom":
            shared = self.bottom(x)
            inputs = [shared] * len(self.tasks)
        elif self.arch == "rankmixer":
            chunks = torch.split(x, self.token_sizes, dim=-1)
            z = torch.stack([proj(c) for proj, c in zip(self.token_proj, chunks)], 1)   # (B, T, W)
            for block in self.blocks:
                z = block(z)
            inputs = [self.pool_drop(z.mean(1))] * len(self.tasks)
        elif self.arch == "mmoe":
            experts = torch.stack([e(x) for e in self.experts], 1)          # (B, E, o)
            inputs = [(torch.softmax(g(x), -1)[..., None] * experts).sum(1) for g in self.gates]
        else:
            shared = [e(x) for e in self.shared]
            inputs = []
            for k, gate in enumerate(self.gates):
                pool = torch.stack([self.specific[k](x)] + shared, 1)
                inputs.append((torch.softmax(gate(x), -1)[..., None] * pool).sum(1))
        return {task: tower(z).squeeze(-1) for task, tower, z in zip(self.tasks, self.towers, inputs)}


# ---------------------------------------------------------------- training

TENSOR_KEYS = ("user", "item", "hist", *ROW_FIELDS)


def _batch(arrays: Mapping[str, np.ndarray], index: np.ndarray, device) -> dict[str, torch.Tensor]:
    return {k: torch.as_tensor(arrays[k][index], device=device).long() for k in TENSOR_KEYS}


def task_loss(logits: Mapping[str, torch.Tensor], arrays, index, weights: Mapping[str, float], device) -> torch.Tensor:
    total = 0.0
    for task, logit in logits.items():
        y = torch.as_tensor(arrays[task][index], device=device)
        if task == "watch":
            ok = torch.isfinite(y)
            if not ok.any():
                continue
            loss = F.binary_cross_entropy_with_logits(logit[ok], y[ok])
        else:
            loss = F.binary_cross_entropy_with_logits(logit, y)
        total = total + weights[task] * loss
    return total


@torch.no_grad()
def predict(model: MultiTaskRanker, arrays: Mapping[str, np.ndarray], batch_size: int = 16384,
            device: str = "cpu") -> dict[str, np.ndarray]:
    model.eval()
    n = len(arrays["user"])
    out = {t: np.zeros(n, np.float32) for t in model.tasks}
    for lo in range(0, n, batch_size):
        index = np.arange(lo, min(n, lo + batch_size))
        logits = model(_batch(arrays, index, device))
        for task, value in logits.items():
            out[task][index] = torch.sigmoid(value).cpu().numpy()
    return out


def watch_ms(prep: Prepared, arrays: Mapping[str, np.ndarray], percentile: np.ndarray) -> np.ndarray:
    """Map predicted within-bucket percentiles back to milliseconds with the training quantiles (D2Q)."""
    out = np.full(len(percentile), np.nan)
    bucket = arrays["duration_bucket"] - 1
    for b, reference in enumerate(prep.bucket_quantiles):
        rows = bucket == b
        if rows.any() and len(reference):
            out[rows] = np.quantile(reference, np.clip(percentile[rows], 0, 1))
    unknown = ~np.isfinite(out)
    out[unknown] = percentile[unknown] * np.nanmedian(np.concatenate(prep.bucket_quantiles))
    return out


def evaluate(prep: Prepared, arrays: Mapping[str, np.ndarray], preds: Mapping[str, np.ndarray],
             seed: int = 2025) -> dict:
    users = arrays["user_raw"]
    out = {}
    for task in BINARY_TASKS:
        if task in preds:
            out[f"AUC_{task}"] = KM.auc(arrays[task], preds[task])
            out[f"GAUC_{task}"] = KM.gauc(arrays[task], preds[task], users)
    if "watch" in preds:
        pred_ms = watch_ms(prep, arrays, preds["watch"])
        out["XAUC_watch"] = KM.xauc(arrays["play_time_ms"], pred_ms, users, seed)
        ok = np.isfinite(arrays["watch"])
        out["XAUC_watch_pct"] = KM.xauc(arrays["watch"][ok], preds["watch"][ok], users[ok], seed)
    if "long_view" in preds:
        out["NDCG@10_long_view"] = float(KM.ndcg_lists(arrays["long_view"], preds["long_view"], users,
                                                       arrays["item_raw"], 10).mean())
    if "click" in preds:
        out["NDCG@10_long_view_by_click"] = float(KM.ndcg_lists(arrays["long_view"], preds["click"], users,
                                                                arrays["item_raw"], 10).mean())
    scored = [v for k, v in out.items() if k.startswith("AUC_") or k == "XAUC_watch"]
    out["mean_AUC_XAUC"] = float(np.mean([v for v in scored if v is not None])) if scored else None
    return out


def fit(prep: Prepared, cfg: Mapping, seed: int, *, device: str = "cpu", log=print, checkpoint: Path | None = None,
        max_minutes: float = 1e9) -> tuple[MultiTaskRanker, dict]:
    """Train with early stopping on validation mean(AUC of binary tasks, watch XAUC); resumable."""
    torch.manual_seed(seed)
    model = MultiTaskRanker(prep, cfg).to(device)
    opt = torch.optim.Adam(model.parameters(), lr=cfg["lr"], weight_decay=cfg["weight_decay"])
    train, val = prep.rows["train"], prep.rows["val"]
    state = {"epoch": 0, "best": -1.0, "best_epoch": 0, "bad": 0, "log": [], "best_state": None, "seconds": 0.0}
    if checkpoint is not None and checkpoint.exists():
        ck = torch.load(checkpoint, map_location=device, weights_only=False)
        model.load_state_dict(ck["model"])
        opt.load_state_dict(ck["optimizer"])
        state = ck["state"]
        log(f"resumed at epoch {state['epoch']}")
    start, last = time.perf_counter(), 0.0
    n = len(train["user"])
    while state["epoch"] < cfg["max_epochs"] and state["bad"] < cfg["patience"]:
        if last and time.perf_counter() - start + 1.1 * last > max_minutes * 60:
            return model, {**state, "status": "paused"}
        t0 = time.perf_counter()
        epoch = state["epoch"] + 1
        rng = np.random.default_rng([seed, epoch])
        torch.manual_seed(seed * 1000 + epoch)
        model.train()
        order = rng.permutation(n)
        total = 0.0
        for lo in range(0, n, cfg["batch_size"]):
            index = order[lo:lo + cfg["batch_size"]]
            loss = task_loss(model(_batch(train, index, device)), train, index, cfg["task_weights"], device)
            opt.zero_grad(set_to_none=True)
            loss.backward()
            opt.step()
            total += float(loss.detach()) * len(index)
        metrics = evaluate(prep, val, predict(model, val, device=device), seed)
        metric = metrics["mean_AUC_XAUC"]
        if metric > state["best"]:
            state.update(best=metric, best_epoch=epoch, bad=0,
                         best_state={k: v.detach().clone() for k, v in model.state_dict().items()})
        else:
            state["bad"] += 1
        last = time.perf_counter() - t0
        state["epoch"] = epoch
        state["seconds"] += last
        state["log"].append({"epoch": epoch, "loss": round(total / n, 5), "seconds": round(last, 1),
                             **{k: (round(v, 5) if isinstance(v, float) else v) for k, v in metrics.items()}})
        log(f"epoch {epoch} loss={total / n:.4f} val mean={metric:.4f} " +
            " ".join(f"{k}={v:.4f}" for k, v in metrics.items() if k.startswith(("AUC", "XAUC")) and v is not None)
            + f" ({last:.0f}s)")
        if checkpoint is not None:
            tmp = checkpoint.with_name(checkpoint.name + ".tmp")
            torch.save({"model": model.state_dict(), "optimizer": opt.state_dict(), "state": state}, tmp)
            tmp.replace(checkpoint)
    model.load_state_dict(state["best_state"])
    return model, {**state, "status": "done"}


def prediction_frame(prep: Prepared, split: str, preds: Mapping[str, np.ndarray]) -> pd.DataFrame:
    a = prep.rows[split]
    frame = pd.DataFrame({"query_id": a["query_id"], "user": a["user_raw"], "item_id": a["item_raw"],
                          "date": a["date"], **{t: a[t] for t in BINARY_TASKS}, "watch_pct": a["watch"],
                          "play_time_ms": a["play_time_ms"], "duration_ms": a["duration_ms"]})
    for task, values in preds.items():
        frame[f"p_{task}"] = values
    if "watch" in preds:
        frame["p_watch_ms"] = watch_ms(prep, a, preds["watch"]).astype(np.float32)
    return frame
