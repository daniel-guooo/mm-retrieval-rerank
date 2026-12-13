"""JSON configs for V3 modules: loading, field validation and a stable hash.

Each module declares its own schema next to its code, e.g.::

    SCHEMA = {"history_len": int, "folds": int, "seed": int}
    cfg = load_config(CONFIG_DIR / "queries.json", schema=SCHEMA)

Unknown keys are refused (typos fail loudly). Keys starting with ``_`` are comments.
The resolved config and its hash are written into every artifact sidecar.
"""
from __future__ import annotations

import hashlib
import json
from pathlib import Path
from typing import Any, Mapping

Schema = Mapping[str, Any]


def canonical(cfg: Mapping) -> str:
    return json.dumps(cfg, sort_keys=True, ensure_ascii=False, separators=(",", ":"), allow_nan=False)


def config_hash(cfg: Mapping) -> str:
    return hashlib.sha256(canonical(cfg).encode("utf-8")).hexdigest()


def _check(value, expected, where: str) -> None:
    if isinstance(expected, Mapping):
        if not isinstance(value, Mapping):
            raise TypeError(f"{where}: expected an object")
        validate(value, expected, where)
        return
    if isinstance(expected, list):
        if not isinstance(value, list):
            raise TypeError(f"{where}: expected a list")
        if expected:
            for index, element in enumerate(value):
                _check(element, expected[0], f"{where}[{index}]")
        return
    if expected is float:
        ok = isinstance(value, (int, float)) and not isinstance(value, bool)
    elif expected is int:
        ok = isinstance(value, int) and not isinstance(value, bool)
    elif expected is Any:
        ok = True
    else:
        ok = isinstance(value, expected)
    if not ok:
        name = getattr(expected, "__name__", str(expected))
        raise TypeError(f"{where}: expected {name}, got {type(value).__name__}")


def validate(cfg: Mapping, schema: Schema, where: str = "config") -> dict:
    data = {k: v for k, v in cfg.items() if not str(k).startswith("_")}
    unknown = sorted(set(data) - set(schema))
    if unknown:
        raise KeyError(f"{where}: unknown keys {unknown}")
    missing = sorted(set(schema) - set(data))
    if missing:
        raise KeyError(f"{where}: missing keys {missing}")
    for key, expected in schema.items():
        _check(data[key], expected, f"{where}.{key}")
    return data


def load_config(path: Path, schema: Schema | None = None, overrides: Mapping | None = None) -> dict:
    cfg = json.loads(Path(path).read_text(encoding="utf-8"))
    if overrides:
        cfg = {**cfg, **overrides}
    return validate(cfg, schema, str(path)) if schema is not None else {k: v for k, v in cfg.items()
                                                                         if not str(k).startswith("_")}


def sidecar(cfg: Mapping) -> dict:
    return {"config": dict(cfg), "config_sha256": config_hash(cfg)}
