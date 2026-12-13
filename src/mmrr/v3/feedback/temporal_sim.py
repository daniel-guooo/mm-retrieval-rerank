"""v3-temporal-sim: static vs daily-incremental vs full-retrain on the protocol B stream (design doc 10.1).

Modes (all start from the same base state: user model, behaviour graph and popularity fitted on the
training period, i.e. the first 80% of interactions):

- ``static``            nothing is updated after the cut (user histories are still real time);
- ``update_graph_pop``  graph, popularity and ID vocabulary follow the stream, the user model does not;
- ``incremental``       after evaluating a unit, one pass of fine-tuning on that unit's queries, and the
                        graph / popularity / ID vocabulary updates (Monolith-style daily training);
- ``retrain``           for a few sampled units, a user model trained from scratch on everything before
                        the unit (the base model's best epoch count), graph and popularity rebuilt.

Every unit is evaluated before anything learns from it ("next day"). Each query gets the full-catalog
rank (history excluded, ties by item id) of its target under: the user model alone, each behaviour
graph alone (with and without time decay), popularity alone, and every fusion
z(user model) + wg * z(graph) + wp * z(popularity) of the configured grid (z = per-query standardisation
over the catalog). The fusion weights are chosen per mode on validation units only.
"""
from __future__ import annotations

import time
from dataclasses import dataclass
from pathlib import Path
from typing import Mapping

import numpy as np
import pandas as pd
import torch

from mmrr.artifacts import load_json, save_json
from mmrr.v3 import paths
from mmrr.v3.config import config_hash
from mmrr.v3.eval import metrics as M
from mmrr.v3.feedback.graph import BehaviorGraph, DecayedPopularity
from mmrr.v3.feedback.stream import Stream, eval_queries, load_stream
from mmrr.v3.feedback.temporal_model import StreamUserModel
from mmrr.v3.user_model.data import FIRST_ITEM, Catalog, load_catalog, load_item_inputs

MODES = ("static", "update_graph_pop", "incremental", "retrain")
GRAPHS = {"graph": None, "graph_nodecay": 0.0}   # None = configured half-life
MODEL_KEYS = ("history_len", "item_encoding", "id_min_freq", "id_dropout", "width", "layers", "heads", "ffn_mult",
              "dropout", "temperature", "time_bias", "time_buckets", "mask_seen", "lr", "weight_decay",
              "warmup_epochs", "lr_decay_epochs", "ema_decay", "batch_targets", "max_epochs", "patience", "bf16")


def model_hash(cfg: Mapping) -> str:
    """Hash of the keys that define the base user model (fine-tuning, graph and fusion keys excluded)."""
    return config_hash({k: cfg[k] for k in MODEL_KEYS})


def fusion_grid(cfg: Mapping) -> list[tuple[float, float]]:
    return [(float(g), float(p)) for g in cfg["fusion_graph_weights"] for p in cfg["fusion_pop_weights"]]


@dataclass
class Context:
    cfg: dict
    stream: Stream
    queries: pd.DataFrame
    catalog: Catalog
    inputs: object
    root: Path
    hashes: dict
    device: str = "cpu"

    def index(self, items) -> np.ndarray:
        """Raw item ids -> catalog index 0..N-1 (-1 when not in the catalog)."""
        return self.catalog.rows(np.asarray(items, dtype=np.int64)) - FIRST_ITEM


def load_context(cfg: Mapping, temporal_dir: Path, root: Path, clip_dir: Path | None = None,
                 device: str = "cpu") -> Context:
    stream = load_stream(temporal_dir)
    queries = eval_queries(temporal_dir, stream, cfg["history_len"])
    catalog, cat_hash = load_catalog(clip_dir)
    item_cfg = {"item_encoding": ["content"] if "content" in cfg["item_encoding"] else [], "content_vectors": "clip",
                "semantic_ids": ""}
    inputs = load_item_inputs(item_cfg, catalog, None, clip_dir)
    return Context(dict(cfg), stream, queries, catalog, inputs, Path(root),
                   {**stream.hashes, **cat_hash, **inputs.hashes}, device)


# ---------------------------------------------------------------- base state

def _evaluate_um(ctx: Context, um: StreamUserModel, frame: pd.DataFrame) -> np.ndarray:
    ranks = np.zeros(len(frame), dtype=np.int64)
    targets = ctx.index(frame["target"])
    histories, times = frame["history"].tolist(), frame["history_times"].tolist()
    for lo, scores in um.score(histories, times):
        hi = lo + len(scores)
        ranks[lo:hi] = _ranks(_mask(scores, [ctx.index(h) for h in histories[lo:hi]]),
                              torch.as_tensor(targets[lo:hi]))
    return ranks


def base_dir(ctx: Context, seed: int) -> Path:
    return ctx.root / "base" / f"{model_hash(ctx.cfg)[:12]}-s{seed}"


def base_state(ctx: Context, seed: int, threads: int = 4, max_minutes: float = 1e9, log=print) -> dict | None:
    """User model fitted on the training period with early stopping on validation NDCG@10 (static
    evaluation); cached by model hash and seed. Returns None when paused (time budget)."""
    directory = base_dir(ctx, seed)
    path = directory / "state.pt"
    if path.exists():
        return torch.load(path, map_location=ctx.device, weights_only=False)
    directory.mkdir(parents=True, exist_ok=True)
    torch.set_num_threads(threads)
    seqs, times, _ = ctx.stream.sequences_before(0)
    um = StreamUserModel(ctx.cfg, ctx.inputs, seed, ctx.device)
    um.count(np.concatenate(seqs))
    um.grow_vocabulary()
    val = ctx.queries[ctx.queries["split"] == "val"].reset_index(drop=True)

    def evaluate() -> float:
        return M.ndcg([int(r) for r in _evaluate_um(ctx, um, val)], 10)

    result = um.fit(seqs, times, max_epochs=ctx.cfg["max_epochs"], evaluate=evaluate, patience=ctx.cfg["patience"],
                    checkpoint=directory / "checkpoint.pt", max_minutes=max_minutes, log=log)
    if result["status"] != "done":
        return None
    state = {**um.state_dict(), "best_epoch": result["best_epoch"], "val_static_ndcg10": result["best"],
             "log": result["log"], "seconds": result["seconds"], "model_hash": model_hash(ctx.cfg), "seed": seed}
    torch.save(state, path)
    save_json(directory / "meta.json", {k: v for k, v in state.items() if k not in ("model", "freq")})
    (directory / "checkpoint.pt").unlink(missing_ok=True)
    return state


# ---------------------------------------------------------------- graph and popularity

def initial_side_state(ctx: Context, before_unit: int):
    seqs, times, _ = ctx.stream.sequences_before(before_unit)
    now = int(max(int(t[-1]) for t in times))
    idx = [ctx.index(s) for s in seqs]
    graphs = {}
    for name, half_life in GRAPHS.items():
        h = ctx.cfg["graph_half_life_days"] if half_life is None else half_life
        g = BehaviorGraph(ctx.catalog.n_items, ctx.cfg["graph_window"], h, ctx.cfg["graph_recent"])
        g.update(idx, times, [0] * len(idx), now)
        graphs[name] = g
    pop = DecayedPopularity(ctx.catalog.n_items, ctx.cfg["pop_half_life_days"])
    pop.update(np.concatenate(idx), np.concatenate(times), now)
    return graphs, pop


def update_side_state(ctx: Context, unit_index: int, graphs, pop) -> np.ndarray:
    seqs, stamps, starts, flat_items, flat_times = ctx.stream.unit_events(unit_index)
    end = int(flat_times.max())
    idx = [ctx.index(s) for s in seqs]
    for g in graphs.values():
        g.update(idx, stamps, starts, end)
    pop.update(ctx.index(flat_items), flat_times, end)
    return flat_items


# ---------------------------------------------------------------- ranking

def _mask(scores: torch.Tensor, seen) -> torch.Tensor:
    scores = scores.clone()
    for row, items in enumerate(seen):
        items = items[items >= 0]
        if len(items):
            scores[row, torch.as_tensor(items)] = float("-inf")
    return scores


def _ranks(scores: torch.Tensor, target: torch.Tensor) -> np.ndarray:
    """1-based rank of each row's target; ties broken by catalog index (= item id order)."""
    rows = torch.arange(len(target))
    own = scores[rows, target][:, None]
    position = torch.arange(scores.shape[1])[None]
    better = (scores > own) | ((scores == own) & (position < target[:, None]))
    return (better.sum(1) + 1).numpy()


class _FastRanker:
    """Ranks for many score matrices of the same batch: counts strictly better items and falls back to
    the exact tie rule only for rows whose target score is tied with another item."""

    def __init__(self, shape, target: torch.Tensor):
        self.target = target
        self.rows = torch.arange(len(target))

    def __call__(self, scores: torch.Tensor) -> np.ndarray:
        own = scores[self.rows, self.target][:, None]
        ranks = (scores > own).sum(1, dtype=torch.int32) + 1
        tied = ((scores == own).sum(1, dtype=torch.int32) > 1).nonzero().flatten()
        if len(tied):
            ranks[tied] = torch.as_tensor(_ranks(scores[tied], self.target[tied]), dtype=torch.int32)
        return ranks.numpy()


def _z(x: torch.Tensor) -> torch.Tensor:
    return (x - x.mean(1, keepdim=True)) / (x.std(1, keepdim=True) + 1e-8)


def rank_unit(ctx: Context, um: StreamUserModel, graphs, pop, frame: pd.DataFrame, grid) -> dict[str, np.ndarray]:
    """Ranks of every component and fusion for one unit's queries."""
    n = len(frame)
    out = {"um": np.zeros(n, np.int32), "pop": np.zeros(n, np.int32)}
    for name in graphs:
        out[name] = np.zeros(n, np.int32)
        for i in range(len(grid)):
            out[f"fuse_{name}_{i}"] = np.zeros(n, np.int32)
    if n == 0:
        return out
    histories, times = frame["history"].tolist(), frame["history_times"].tolist()
    targets = ctx.index(frame["target"])
    pop_scores = torch.as_tensor(pop.scores(), dtype=torch.float32)[None]
    pop_z = _z(pop_scores)
    for lo, um_scores in um.score(histories, times, batch_size=500):
        hi = lo + len(um_scores)
        seen = [ctx.index(h) for h in histories[lo:hi]]
        tgt = torch.as_tensor(targets[lo:hi])
        rank = _FastRanker(um_scores.shape, tgt)
        um_z = _mask(_z(um_scores), seen)          # -inf on history: every fusion inherits the mask
        out["um"][lo:hi] = rank(um_z)
        out["pop"][lo:hi] = rank(_mask(pop_scores.expand(hi - lo, -1), seen))
        for name, g in graphs.items():
            g_scores = torch.as_tensor(g.scores(seen))
            out[name][lo:hi] = rank(_mask(g_scores, seen))
            g_z = _z(g_scores)
            fused = torch.empty_like(um_z)
            for i, (wg, wp) in enumerate(grid):
                torch.add(um_z, g_z, alpha=wg, out=fused)
                fused.add_(pop_z, alpha=wp)
                out[f"fuse_{name}_{i}"][lo:hi] = rank(fused)
    return out


# ---------------------------------------------------------------- simulation

def simulate(ctx: Context, mode: str, seed: int, splits: tuple[str, ...], state: dict, log=print) -> pd.DataFrame:
    """Run one mode over the units of ``splits`` (in time order); returns one row per query."""
    if mode not in MODES:
        raise ValueError(f"mode must be one of {MODES}")
    cfg, grid = ctx.cfg, fusion_grid(ctx.cfg)
    units = [u for u in ctx.stream.units if u.split in splits]
    if mode == "retrain":
        wanted = {ctx.stream.unit_by_name(name).index for name in cfg["retrain_units"]}
        units = [u for u in units if u.index in wanted]
    frames = []
    um = graphs = pop = None
    if mode != "retrain":
        um = StreamUserModel(cfg, ctx.inputs, seed, ctx.device)
        um.load_state(state)
        graphs, pop = initial_side_state(ctx, 0)
    stream_units = [u for u in ctx.stream.units if u.split in splits]
    for unit in (stream_units if mode != "retrain" else units):
        t0 = time.perf_counter()
        frame = ctx.queries[ctx.queries["unit"] == unit.index].reset_index(drop=True)
        info = {}
        if mode == "retrain":
            um, info = retrain_model(ctx, seed, unit.index, state["best_epoch"], log)
            graphs, pop = initial_side_state(ctx, unit.index)
        if not (pop.now_ms < unit.start_ms and all(g.now_ms < unit.start_ms for g in graphs.values())):
            raise RuntimeError(f"{unit.name}: graph / popularity already contain events of the evaluated unit")
        ranks = rank_unit(ctx, um, graphs, pop, frame, grid)
        rows = frame[["query_id", "user", "split", "unit", "target", "target_new", "target_new_day"]].copy()
        rows["unit_name"] = unit.name
        for key, values in ranks.items():
            rows[f"rank_{key}"] = values
        frames.append(rows)
        if mode in ("incremental", "update_graph_pop"):
            items = update_side_state(ctx, unit.index, graphs, pop)
            um.count(items)
            info["new_ids"] = um.grow_vocabulary()
            if mode == "incremental":
                info["loss"] = um.finetune(frame["history"].tolist(), frame["history_times"].tolist(),
                                           frame["target"].tolist(), lr=cfg["finetune_lr"],
                                           epochs=cfg["finetune_epochs"], batch_size=cfg["finetune_batch"],
                                           seed=seed * 1000 + unit.index)
        r = [int(x) for x in ranks["um"]]
        log(f"[{mode}] {unit.name}: n={len(frame)} um NDCG@10={M.ndcg(r, 10):.4f} HR@10={M.hr(r, 10):.4f} "
            f"{info} ({time.perf_counter() - t0:.0f}s)")
    return pd.concat(frames, ignore_index=True) if frames else pd.DataFrame()


def retrain_model(ctx: Context, seed: int, unit_index: int, epochs: int, log=print):
    directory = ctx.root / "retrain" / f"{model_hash(ctx.cfg)[:12]}-s{seed}-u{unit_index}"
    directory.mkdir(parents=True, exist_ok=True)
    seqs, times, _ = ctx.stream.sequences_before(unit_index)
    um = StreamUserModel(ctx.cfg, ctx.inputs, seed, ctx.device)
    um.count(np.concatenate(seqs))
    um.grow_vocabulary()
    path = directory / "state.pt"
    if path.exists():
        um.load_state(torch.load(path, map_location=ctx.device, weights_only=False))
        return um, {"retrained": "cached"}
    result = um.fit(seqs, times, max_epochs=epochs, evaluate=None, checkpoint=directory / "checkpoint.pt", log=log)
    torch.save(um.state_dict(), path)
    (directory / "checkpoint.pt").unlink(missing_ok=True)
    return um, {"retrained_epochs": result["epoch"], "seconds": round(result["seconds"])}


# ---------------------------------------------------------------- summaries

def metrics_of(ranks: np.ndarray) -> dict:
    r = [int(x) for x in ranks]
    return {"n": len(r), "HR@10": M.hr(r, 10), "NDCG@10": M.ndcg(r, 10), "MRR": M.mrr(r), "Recall@400": M.hr(r, 400)}


def unit_table(frame: pd.DataFrame, column: str) -> list[dict]:
    out = []
    for (unit, name, split), g in frame.groupby(["unit", "unit_name", "split"], sort=True):
        row = {"unit": int(unit), "unit_name": name, "split": split, **metrics_of(g[column].to_numpy())}
        new_day = g.loc[g["target_new_day"], column].to_numpy()
        new_train = g.loc[g["target_new"], column].to_numpy()
        row["n_new_day"], row["HR@10_new_day"] = len(new_day), metrics_of(new_day)["HR@10"] if len(new_day) else None
        row["n_new_train"] = len(new_train)
        row["HR@10_new_train"] = metrics_of(new_train)["HR@10"] if len(new_train) else None
        row["HR@10_seen"] = metrics_of(g.loc[~g["target_new"], column].to_numpy())["HR@10"]
        out.append(row)
    return out


def pooled(frame: pd.DataFrame, column: str, split: str) -> dict:
    g = frame[frame["split"] == split]
    out = metrics_of(g[column].to_numpy())
    for flag, name in (("target_new_day", "new_day"), ("target_new", "new_train")):
        sub = g.loc[g[flag], column].to_numpy()
        out[f"n_{name}"] = len(sub)
        out[f"HR@10_{name}"] = metrics_of(sub)["HR@10"] if len(sub) else None
    out["HR@10_seen"] = metrics_of(g.loc[~g["target_new"], column].to_numpy())["HR@10"]
    return out


def best_fusion(frame: pd.DataFrame, graph: str, n_grid: int) -> int:
    """Index of the fusion weights with the best pooled validation NDCG@10 (ties: smallest index)."""
    val = frame[frame["split"] == "val"]
    scores = [M.ndcg([int(r) for r in val[f"rank_fuse_{graph}_{i}"]], 10) for i in range(n_grid)]
    return int(np.argmax(scores))


def compare(base: pd.DataFrame, variant: pd.DataFrame, column: str, split: str | None, samples: int,
            metric: str = "NDCG@10", unit: int | None = None, base_column: str | None = None) -> dict:
    """Paired bootstrap (variant - base) over the queries both runs ranked."""
    a, b = base, variant
    if split is not None:
        a, b = a[a["split"] == split], b[b["split"] == split]
    if unit is not None:
        a, b = a[a["unit"] == unit], b[b["unit"] == unit]
    common = sorted(set(a["query_id"]) & set(b["query_id"]))
    ra = dict(zip(a["query_id"], a[base_column or column]))
    rb = dict(zip(b["query_id"], b[column]))
    return M.paired_bootstrap({q: int(ra[q]) for q in common}, {q: int(rb[q]) for q in common}, metric,
                              samples=samples)


def summarize(ctx: Context, runs: Mapping[str, pd.DataFrame], splits: tuple[str, ...]) -> dict:
    """Per-mode fusion choice, pooled and per-unit metrics, paired comparisons against ``static``."""
    grid = fusion_grid(ctx.cfg)
    samples = ctx.cfg["bootstrap_samples"]
    summary = {"grid": grid, "modes": {}, "comparisons": {}}
    chosen = {}
    for mode, frame in runs.items():
        if mode == "retrain":
            continue
        info = {"fusion": {}}
        for graph in GRAPHS:
            i = best_fusion(frame, graph, len(grid))
            chosen[(mode, graph)] = i
            info["fusion"][graph] = {"index": i, "graph_weight": grid[i][0], "pop_weight": grid[i][1]}
        frame["rank_final"] = frame[f"rank_fuse_graph_{chosen[(mode, 'graph')]}"]
        frame["rank_final_nodecay"] = frame[f"rank_fuse_graph_nodecay_{chosen[(mode, 'graph_nodecay')]}"]
        info["pooled"] = {split: {c: pooled(frame, f"rank_{c}", split)
                                  for c in ("final", "final_nodecay", "um", "graph", "graph_nodecay", "pop")}
                          for split in splits}
        info["units"] = {c: unit_table(frame, f"rank_{c}") for c in ("final", "um", "graph", "pop")}
        summary["modes"][mode] = info
    if "retrain" in runs and "incremental" in runs:
        frame = runs["retrain"]
        i = chosen[("incremental", "graph")]
        frame["rank_final"] = frame[f"rank_fuse_graph_{i}"]
        summary["modes"]["retrain"] = {
            "fusion": {"graph": {"index": i, "note": "incremental mode's validation choice"}},
            "units": {c: unit_table(frame, f"rank_{c}") for c in ("final", "um")}}
    static = runs.get("static")
    if static is not None:
        for mode, frame in runs.items():
            if mode == "static":
                continue
            comp = {}
            for column in ("final", "um", "graph", "pop"):
                if f"rank_{column}" not in frame:
                    continue
                for split in splits:
                    if mode == "retrain":
                        for unit in sorted(frame.loc[frame["split"] == split, "unit"].unique()):
                            for metric in ("NDCG@10", "HR@10"):
                                comp[f"{column}/{split}/u{unit}/{metric}"] = compare(
                                    static, frame, f"rank_{column}", split, samples, metric, int(unit))
                                comp[f"{column}/{split}/u{unit}/{metric}/vs_incremental"] = compare(
                                    runs["incremental"], frame, f"rank_{column}", split, samples, metric, int(unit)) \
                                    if "incremental" in runs else None
                        continue
                    for metric in ("NDCG@10", "HR@10"):
                        comp[f"{column}/{split}/{metric}"] = compare(static, frame, f"rank_{column}", split, samples,
                                                                     metric)
                    comp[f"{column}/{split}/per_unit_NDCG@10"] = [
                        {"unit": int(u), **compare(static, frame, f"rank_{column}", split, samples, "NDCG@10", int(u))}
                        for u in sorted(frame.loc[frame["split"] == split, "unit"].unique())]
            summary["comparisons"][f"{mode}_vs_static"] = comp
    return summary


def run_dir(run_id: str) -> Path:
    return paths.stage_dir("feedback", run_id)


def load_ranks(directory: Path, mode: str) -> pd.DataFrame | None:
    path = Path(directory) / f"ranks_{mode}.parquet"
    return pd.read_parquet(path) if path.exists() else None


def read_meta(directory: Path) -> dict:
    return load_json(Path(directory) / "meta.json")
