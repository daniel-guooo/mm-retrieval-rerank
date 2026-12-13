"""Protocol B as a stream of days (design doc 10.1).

The training period (timestamp < cut_val) is the start state. The evaluation period is cut into
units = (day, split) rows of ``days.parquet`` (Beijing days; the two days that hold a cut point
are split into two units). A model evaluated on unit u has seen at most the interactions of the
units before u: "next-day" evaluation. User histories are always real time (every earlier
interaction of the user, up to the target), as in the protocol B query tables; what the update
modes change is the model, the behaviour graph and the popularity.

Catalog convention follows the WS4 user model: catalog index i = row i + 2 of the CLIP cache order
(row 0 = PAD, row 1 = UNKNOWN). Content (title + cover CLIP) is catalog information known in
advance (design doc 3.4), so every video can be scored from day one; behaviour-derived WS3
vectors are NOT used here because they were fitted on protocol A users over all time (future
leakage under a time split).
"""
from __future__ import annotations

from dataclasses import dataclass
from pathlib import Path

import numpy as np
import pandas as pd

from mmrr.artifacts import load_json, sha256
from mmrr.v3.data import temporal

EVAL_SPLITS = ("val", "test")


@dataclass
class Unit:
    index: int          # 0.. in time order (evaluation units only)
    day: int
    split: str
    start_ms: int       # first interaction time in the unit
    end_ms: int         # last interaction time in the unit

    @property
    def name(self) -> str:
        return f"{self.day}-{self.split}"


@dataclass
class Stream:
    users: list[str]
    user_index: dict[str, int]
    items: list[np.ndarray]     # per user, raw item ids, oldest first (all splits)
    times: list[np.ndarray]     # per user, ms
    unit_of: list[np.ndarray]   # per user, unit index of each interaction (-1 = training period)
    units: list[Unit]
    cut_val_ms: int
    cut_test_ms: int
    first_unit: dict[int, int]  # item id -> unit index of its first interaction (-1 = training period)
    train_items: set
    hashes: dict

    def unit_by_name(self, name: str) -> Unit:
        for unit in self.units:
            if unit.name == name or str(unit.day) == name:
                return unit
        raise KeyError(f"unknown unit {name!r}; units are {[u.name for u in self.units]}")

    def sequences_before(self, unit_index: int) -> tuple[list[np.ndarray], list[np.ndarray], list[int]]:
        """Each user's interactions before ``unit_index`` (training period = before unit 0)."""
        items, times, owners = [], [], []
        for u, (it, ts, un) in enumerate(zip(self.items, self.times, self.unit_of)):
            keep = un < unit_index
            if keep.sum() >= 1:
                items.append(it[keep])
                times.append(ts[keep])
                owners.append(u)
        return items, times, owners

    def unit_events(self, unit_index: int):
        """Interactions of one unit: per user with any, the full sequence through the unit and the
        position of the unit's first interaction (for graph updates), plus flat (item, time) arrays."""
        seqs, stamps, starts, flat_items, flat_times = [], [], [], [], []
        for it, ts, un in zip(self.items, self.times, self.unit_of):
            where = np.flatnonzero(un == unit_index)
            if not len(where):
                continue
            end = where[-1] + 1
            seqs.append(it[:end])
            stamps.append(ts[:end])
            starts.append(int(where[0]))
            flat_items.append(it[where])
            flat_times.append(ts[where])
        return (seqs, stamps, starts, np.concatenate(flat_items) if flat_items else np.zeros(0, np.int64),
                np.concatenate(flat_times) if flat_times else np.zeros(0, np.int64))

    def history(self, user: str, end: int, limit: int) -> tuple[np.ndarray, np.ndarray]:
        u = self.user_index[user]
        lo = max(0, end - limit)
        return self.items[u][lo:end], self.times[u][lo:end]


def load_stream(directory: Path) -> Stream:
    directory = Path(directory)
    meta = load_json(directory / "meta.json")
    inter = pd.read_parquet(directory / "interactions.parquet")
    days = pd.read_parquet(directory / "days.parquet")
    order = {"train": 0, "val": 1, "test": 2}
    inter = inter.sort_values(["user", "position"], kind="stable").reset_index(drop=True)
    if (inter.groupby("user")["timestamp"].diff().dropna() <= 0).any():
        raise ValueError("interactions must be strictly time-ordered within each user")
    eval_days = days[days["split"].isin(EVAL_SPLITS)].copy()
    eval_days["_o"] = eval_days["split"].map(order)
    eval_days = eval_days.sort_values(["day", "_o"]).reset_index(drop=True)
    unit_key = {(int(d), str(s)): i for i, (d, s) in enumerate(zip(eval_days["day"], eval_days["split"]))}
    keys = list(zip(inter["day"].astype(int), inter["split"].astype(str)))
    unit_col = np.asarray([unit_key.get(k, -1) if k[1] != "train" else -1 for k in keys], dtype=np.int64)
    if ((unit_col == -1) != (inter["split"] == "train").to_numpy()).any():
        raise ValueError("every evaluation interaction must belong to a unit")
    inter["unit"] = unit_col
    units = []
    for (d, s), i in unit_key.items():
        sel = inter.loc[inter["unit"] == i, "timestamp"]
        units.append(Unit(i, d, s, int(sel.min()), int(sel.max())))
    units.sort(key=lambda u: u.index)
    for a, b in zip(units, units[1:]):
        if not a.end_ms < b.start_ms:
            raise ValueError(f"units overlap in time: {a.name} / {b.name}")
    if units and not units[0].start_ms >= meta["cut_val_ms"]:
        raise ValueError("first unit starts before the validation cut")

    users, items, times, unit_of = [], [], [], []
    for user, group in inter.groupby("user", sort=True):
        users.append(str(user))
        items.append(group["item_id"].to_numpy(np.int64))
        times.append(group["timestamp"].to_numpy(np.int64))
        unit_of.append(group["unit"].to_numpy(np.int64))
    first = inter.sort_values("timestamp").drop_duplicates("item_id")
    first_unit = dict(zip(first["item_id"].astype(int), first["unit"].astype(int)))
    train_items = set(inter.loc[inter["split"] == "train", "item_id"].astype(int))
    hashes = {f"temporal/{name}": sha256(directory / name)
              for name in ("interactions.parquet", "days.parquet", "queries_val.parquet", "queries_test.parquet")}
    return Stream(users, {u: i for i, u in enumerate(users)}, items, times, unit_of, units,
                  int(meta["cut_val_ms"]), int(meta["cut_test_ms"]), first_unit, train_items, hashes)


def eval_queries(directory: Path, stream: Stream, history_len: int) -> pd.DataFrame:
    """Validation and test queries with their unit, history times and the two new-video flags.

    ``target_new_day``: the target's first interaction is in this unit (no model state has seen it);
    ``target_new`` (from WS1): never seen in the training period."""
    frames = []
    for split in EVAL_SPLITS:
        frame = temporal.read_temporal_queries(Path(directory), split)
        frames.append(frame)
    q = pd.concat(frames, ignore_index=True)
    unit_key = {(u.day, u.split): u.index for u in stream.units}
    q["unit"] = [unit_key[(int(d), str(s))] for d, s in zip(q["day"], q["split"])]
    hist_items, hist_times = [], []
    for user, end, history in zip(q["user"], q["prefix_end"], q["history"]):
        it, ts = stream.history(str(user), int(end), history_len)
        if [int(i) for i in it] != [int(i) for i in history][-history_len:]:
            raise ValueError(f"query {user}__{end}: history does not match the interaction stream")
        hist_items.append(it)
        hist_times.append(ts)
    q["history"] = [list(map(int, h)) for h in hist_items]
    q["history_times"] = [list(map(int, t)) for t in hist_times]
    q["target_new_day"] = [stream.first_unit[int(t)] == int(u) for t, u in zip(q["target"], q["unit"])]
    return q.sort_values(["unit", "timestamp", "query_id"], kind="stable").reset_index(drop=True)
