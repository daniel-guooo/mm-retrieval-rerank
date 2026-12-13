"""``configs/v3/release.json``: seeds, the per-seed chain template, the decision rule and the declared controls.

A seed's serving config is ``serve.json`` with ``user_model``, ``prerank`` and ``ranker`` pointed at that seed's
artifacts. The three must come from the same seed: the pre-ranker and the ranker were trained on features of one
WS4 model, and a ranker given a different serving model silently loads its own copy (slower, and not the chain
that was measured). ``check_chain`` reads each artifact's own record of the user model it was built on.
"""
from __future__ import annotations

import copy
import json
from pathlib import Path
from typing import Any, Mapping

from mmrr.v3 import paths
from mmrr.v3.config import load_config, validate

RELEASE_CONFIG = paths.CONFIG_DIR / "release.json"
CONTROL_KINDS = ("v2_reference", "serve", "user_model", "baseline")
SCHEMA = {
    "seeds": [int],
    "mainline_seed": int,
    "chain": {"user_model": str, "prerank": str, "ranker": str},
    "serve": str,
    "eval_serve_overrides": dict,
    "decision": {"metric": str, "metrics": [str], "required_seeds": int, "hr10_gate": float,
                 "p95_budget_ms": float, "samples": int, "bootstrap_seed": int},
    "controls": [dict],
}


class ChainError(ValueError):
    pass


def load(path: Path | None = None) -> dict:
    cfg = load_config(Path(path) if path else RELEASE_CONFIG, SCHEMA)
    check_controls(cfg)
    if cfg["mainline_seed"] not in cfg["seeds"]:
        raise ChainError("mainline_seed must be one of seeds")
    return cfg


def check_controls(cfg: Mapping) -> None:
    names = [c.get("name") for c in cfg["controls"]]
    if len(set(names)) != len(names) or not all(names):
        raise ChainError("controls need unique non-empty names")
    for control in cfg["controls"]:
        kind = control.get("kind")
        if kind not in CONTROL_KINDS:
            raise ChainError(f"control {control['name']}: kind must be one of {CONTROL_KINDS}")
        if kind == "serve" and "seed" not in control:
            raise ChainError(f"control {control['name']}: serve controls need a seed")
        if kind in ("user_model", "baseline") and "path" not in control:
            raise ChainError(f"control {control['name']}: {kind} controls need a path")
        unknown = set(control) - {"name", "kind", "seed", "overrides", "path", "note"}
        if unknown:
            raise ChainError(f"control {control['name']}: unknown keys {sorted(unknown)}")
    serve = [c for c in cfg["controls"] if c["kind"] == "serve" and not c.get("overrides")]
    if not any(c["seed"] == cfg["mainline_seed"] for c in serve):
        raise ChainError("controls must include the unmodified mainline chain")
    if not any(c["kind"] == "v2_reference" for c in cfg["controls"]):
        raise ChainError("controls must include the frozen V2 reference")


def mainline_control(cfg: Mapping) -> dict:
    return next(c for c in cfg["controls"]
                if c["kind"] == "serve" and not c.get("overrides") and c["seed"] == cfg["mainline_seed"])


def chain_names(cfg: Mapping, seed: int) -> dict[str, str]:
    """``{"user_model": "ws4/user_model_ws3_v2_s2025", ...}`` for one seed."""
    return {stage: template.format(seed=seed) for stage, template in cfg["chain"].items()}


def base_serve(cfg: Mapping) -> dict:
    from mmrr.v3.serve import SCHEMA as SERVE_SCHEMA, resolve

    return load_config(resolve(cfg["serve"]), SERVE_SCHEMA)


def serve_config(cfg: Mapping, seed: int, overrides: Mapping | None = None, base: Mapping | None = None) -> dict:
    """serve.json with the seed's user model, pre-ranker and ranker (then ``overrides``), validated."""
    from mmrr.v3.serve import SCHEMA as SERVE_SCHEMA

    out = copy.deepcopy(dict(base) if base is not None else base_serve(cfg))
    names = chain_names(cfg, seed)
    out["user_model"] = {"path": f"shared:artifacts/{names['user_model']}", "fold": None}
    for stage in ("prerank", "ranker"):
        spec = dict(out.get(stage) or {})
        if not spec.get("factory"):
            raise ChainError(f"serve.json has no {stage} factory to point at {names[stage]}")
        spec["path"] = f"shared:artifacts/{names[stage]}"
        spec.pop("version", None)
        out[stage] = spec
    out.update(copy.deepcopy(dict(overrides or {})))
    return validate(out, SERVE_SCHEMA, f"serve[s{seed}]")


def eval_serve_config(cfg: Mapping, control: Mapping, base: Mapping | None = None) -> dict:
    """Serving config of a serve control for accuracy runs: the chain, then ``eval_serve_overrides`` (no
    request deadline), then the control's own overrides."""
    overrides = {**dict(cfg.get("eval_serve_overrides") or {}), **dict(control.get("overrides") or {})}
    return serve_config(cfg, control["seed"], overrides, base)


def artifact_name(spec_path: str | None) -> str | None:
    """``shared:artifacts/ws4/user_model_x/`` -> ``user_model_x``."""
    if not spec_path:
        return None
    return str(spec_path).split(":", 1)[-1].rstrip("/").rsplit("/", 1)[-1]


def _ranker_user_model(root: Path) -> str | None:
    config = root / "config.json"
    if config.is_file():
        return json.loads(config.read_text(encoding="utf-8")).get("user_model_artifact")
    import torch

    return torch.load(root / "model.pt", map_location="cpu", weights_only=False)["config"].get("user_model_artifact")


def _prerank_user_model(root: Path) -> str | None:
    meta = json.loads((root / "meta.json").read_text(encoding="utf-8"))
    user_model = meta.get("user_model") or {}
    return user_model.get("path_name") if isinstance(user_model, Mapping) else str(user_model)


def check_chain(serve_cfg: Mapping) -> dict[str, Any]:
    """Which WS4 model each stage of a serving config was built on; raises ChainError on a mix."""
    from mmrr.v3.serve import resolve

    user_model = artifact_name((serve_cfg.get("user_model") or {}).get("path"))
    if user_model is None:
        raise ChainError("serving config has no WS4 user model path")
    found = {"user_model": user_model}
    for stage, reader in (("prerank", _prerank_user_model), ("ranker", _ranker_user_model)):
        spec = serve_cfg.get(stage) or {}
        if not spec.get("path"):
            found[stage] = None
            continue
        root = resolve(spec["path"])
        if not root.is_dir():
            raise ChainError(f"{stage} artifact missing: {spec['path']}")
        found[stage] = reader(root)
    problems = [f"{stage} was built on {name}, serving uses {user_model}"
                for stage, name in found.items() if stage != "user_model" and name is not None and name != user_model]
    if problems:
        raise ChainError("; ".join(problems))
    return found


def missing_artifacts(cfg: Mapping, seeds=None) -> dict[int, list[str]]:
    """Seed -> chain artifacts not yet published (nothing listed = the seed's chain is complete)."""
    root = paths.shared_root()
    out = {}
    for seed in (cfg["seeds"] if seeds is None else seeds):
        names = chain_names(cfg, seed)
        out[seed] = [name for name in names.values()
                     if root is None or not (root / "artifacts" / name / "MANIFEST.json").is_file()]
    return out
