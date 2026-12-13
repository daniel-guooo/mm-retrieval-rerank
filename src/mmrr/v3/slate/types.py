"""Data types shared by the slate policy and the serving chain (design doc 4.2, 4.3).

``Pool`` is the WS7 stand-in for WS5's ``CandidatePool``: the slate and the serving chain only read
``items``, ``route_scores``, ``route_ranks`` and ``sources``, so any object exposing those attributes
(WS5's class included) works. ``Slate`` is what ``SlatePolicy.arrange`` and ``recommend`` return.
"""
from __future__ import annotations

from dataclasses import dataclass, field
from typing import Mapping, Sequence

import numpy as np


def _present(value) -> bool:
    return value is not None and not (isinstance(value, float) and not np.isfinite(value))


@dataclass
class Pool:
    items: list[int]
    route_scores: dict[str, list] = field(default_factory=dict)
    route_ranks: dict[str, list] = field(default_factory=dict)
    scores: list[float] | None = None          # merge / pre-rank score, aligned with items
    sources: list[list[str]] | None = None     # routes that retrieved each item (derived when None)
    version: str = ""

    def __post_init__(self):
        self.items = [int(i) for i in self.items]
        for name, table in (("route_scores", self.route_scores), ("route_ranks", self.route_ranks)):
            for route, values in table.items():
                if len(values) != len(self.items):
                    raise ValueError(f"pool {name}[{route}] is not aligned with items")
        if self.scores is not None and len(self.scores) != len(self.items):
            raise ValueError("pool scores are not aligned with items")
        if self.sources is not None and len(self.sources) != len(self.items):
            raise ValueError("pool sources are not aligned with items")

    def __len__(self) -> int:
        return len(self.items)

    @property
    def routes(self) -> list[str]:
        return sorted(set(self.route_ranks) | set(self.route_scores))

    def subset(self, indices: Sequence[int]) -> "Pool":
        indices = [int(i) for i in indices]
        pick = lambda values: [values[i] for i in indices]  # noqa: E731
        return Pool([self.items[i] for i in indices],
                    {r: pick(v) for r, v in self.route_scores.items()},
                    {r: pick(v) for r, v in self.route_ranks.items()},
                    None if self.scores is None else pick(self.scores),
                    None if self.sources is None else pick(self.sources), self.version)

    @classmethod
    def from_row(cls, row: Mapping) -> "Pool":
        """A candidate-manifest row (4.2): ``candidates``, ``scores``, ``route_scores``, ``route_ranks``."""
        return cls(list(row["candidates"]), dict(row.get("route_scores") or {}), dict(row.get("route_ranks") or {}),
                   list(row["scores"]) if row.get("scores") is not None else None, row.get("sources"),
                   str(row.get("pool_version", "")))


def derive_sources(items: Sequence[int], table: Mapping[str, Sequence]) -> list[list[str]]:
    routes = sorted(table)
    return [[r for r in routes if _present(table[r][i])] for i in range(len(items))]


def pool_sources(pool, indices: Sequence[int] | None = None) -> list[list[str]]:
    """Sources of any pool-like object at ``indices`` (all items when None): its ``sources`` attribute,
    else the routes with a rank (or score) for the item."""
    indices = range(len(pool.items)) if indices is None else [int(i) for i in indices]
    sources = getattr(pool, "sources", None)
    if sources is not None:
        return [list(sources[i]) for i in indices]
    table = getattr(pool, "route_ranks", None) or getattr(pool, "route_scores", None) or {}
    routes = sorted(table)
    return [[r for r in routes if _present(table[r][i])] for i in indices]


def pool_routes(pool) -> set[str]:
    return set(getattr(pool, "route_ranks", None) or {}) | set(getattr(pool, "route_scores", None) or {})


REASONS = ("rank", "mmr_swap", "dispersal_swap", "explore", "popularity")


@dataclass
class Slate:
    items: list[int]
    scores: list[float]
    sources: list[list[str]]
    reasons: list[str]
    ranker_ranks: list[int | None]
    order: list[int]                           # full final order (slate, then the rest in ranker order)
    fallbacks: list[str] = field(default_factory=list)
    model_versions: dict = field(default_factory=dict)
    fallback_level: int = 0
    timing_ms: dict = field(default_factory=dict)
    applied: dict = field(default_factory=dict)

    def to_row(self, query_id: str, user: str, target: int | None = None, **extra) -> dict:
        row = {"query_id": query_id, "user": user, "items": [int(i) for i in self.items],
               "scores": [round(float(s), 6) for s in self.scores], "sources": self.sources,
               "reasons": list(self.reasons), "ranker_ranks": self.ranker_ranks,
               "fallback_level": int(self.fallback_level), "fallbacks": list(self.fallbacks),
               "model_versions": dict(self.model_versions)}
        if target is not None:
            row["target"] = int(target)
            row["target_rank"] = rank_of(self.order, target)
        row.update(extra)
        return row


def rank_of(order: Sequence[int], item: int | None) -> int | None:
    if item is None:
        return None
    for position, value in enumerate(order, 1):
        if value == item:
            return position
    return None
