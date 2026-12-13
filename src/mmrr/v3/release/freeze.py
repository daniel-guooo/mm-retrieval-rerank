"""``frozen_v3.json`` (design doc 11.4): everything the test result depends on, by sha256.

Sections:
- ``configs``: every ``configs/v3/*.json`` and the V2 config the fallback tier reads, plus the expanded serving
  config of each declared serve control (so the per-seed chains are pinned too);
- ``artifacts``: weights and indexes, i.e. each published artifact directory the declared chains read
  (``verify_published`` first; the MANIFEST's own sha256 pins every file in it);
- ``bundle``: the shared data bundle (``SHA256SUMS``) and the local copies serving and evaluation read
  (MicroLens splits, CLIP cache, V2 frozen weights); the V2 test reference is pinned by its SHA256SUMS line,
  so freezing does not open it;
- ``queries``: the validation and test query tables by content (query ids, histories, targets);
- ``code``: git commit and a digest of ``src/mmrr`` and ``scripts/pipeline.py``;
- ``controls`` and ``decision``: the pre-declared test comparisons and the rule, copied from release.json.

``verify`` recomputes every hash and lists what changed; ``v3-test-once`` refuses to run on any difference.
"""
from __future__ import annotations

import hashlib
import json
from pathlib import Path
from typing import Iterable, Mapping

from mmrr.artifacts import save_json, sha256
from mmrr.io import git_commit
from mmrr.v3 import contracts, paths
from mmrr.v3.config import canonical, config_hash
from mmrr.v3.release import spec

FROZEN_NAME = "frozen_v3.json"
WS3_ARTIFACTS = ("item_table", "vectors_aligned", "semantic_ids", "hashtags", "vectors_clip", "semantic_ids_clip")
CODE_ROOTS = ("src/mmrr", "scripts/pipeline.py")
V2_TEST_REFERENCE = "seed_outputs/v2_reference/test_only_frozen_v2/ranks.jsonl"


def output_path() -> Path:
    return paths.V3_OUTPUT / FROZEN_NAME


def report_path() -> Path:
    return paths.REPORT_DIR / FROZEN_NAME


def combined(entries: Mapping[str, str]) -> str:
    digest = hashlib.sha256()
    for name in sorted(entries):
        digest.update(f"{name}\t{entries[name]}\n".encode("utf-8"))
    return digest.hexdigest()


def tree_files(root: Path, base: Path, suffixes: tuple[str, ...] | None = None) -> dict[str, str]:
    root = Path(root)
    files = [root] if root.is_file() else sorted(p for p in root.rglob("*") if p.is_file())
    out = {}
    for path in files:
        if "__pycache__" in path.parts or path.suffix in (".pyc", ".pyo"):
            continue
        if suffixes and path.suffix not in suffixes:
            continue
        out[str(path.relative_to(base)).replace("\\", "/")] = sha256(path)
    return out


def code_entry(repo: Path | None = None) -> dict:
    repo = Path(repo or paths.REPO_ROOT)
    files = {}
    for root in CODE_ROOTS:
        files.update(tree_files(repo / root, repo, (".py",)))
    return {"git_commit": git_commit(), "sha256": combined(files), "n_files": len(files)}


def config_entry(cfg: Mapping, repo: Path | None = None) -> dict:
    from mmrr.v3.serve import resolve

    repo = Path(repo or paths.REPO_ROOT)
    files = tree_files(repo / "configs" / "v3", repo, (".json",))
    base = spec.base_serve(cfg)
    v2_config = (base.get("v2") or {}).get("v2_config")
    if v2_config:
        files[str(resolve(v2_config).relative_to(repo)).replace("\\", "/")] = sha256(resolve(v2_config))
    expanded = {}
    for control in cfg["controls"]:
        if control["kind"] == "serve":
            serve_cfg = spec.eval_serve_config(cfg, control, base)
            expanded[control["name"]] = {"config": serve_cfg, "config_sha256": config_hash(serve_cfg)}
    return {"files": files, "sha256": combined(files), "serve_controls": expanded}


def artifact_dirs(cfg: Mapping) -> list[str]:
    """Shared-store paths (relative) of every artifact a declared system reads."""
    out =[f"artifacts/ws3/{name}" for name in WS3_ARTIFACTS]
    base = spec.base_serve(cfg)
    for control in cfg["controls"]:
        if control["kind"] == "serve":
            out += [f"artifacts/{name}" for name in spec.chain_names(cfg, control["seed"]).values()]
        elif control["kind"] in ("user_model", "baseline"):
            out.append(str(control["path"]).split(":", 1)[-1].rstrip("/"))
    for key in ("interest", "towers"):
        value = (base.get("v2") or {}).get(key)
        if value and str(value).startswith("shared:"):
            out.append(str(value).split(":", 1)[1].rstrip("/"))
    return list(dict.fromkeys(out))


def artifact_entry(rel: str, verify: bool = True) -> dict:
    root = paths.shared_root()
    directory = root / rel
    manifest = directory / "MANIFEST.json"
    if manifest.is_file():
        if verify:
            contracts.verify_published(directory)
        files = json.loads(manifest.read_text(encoding="utf-8"))["files"]
        return {"manifest_sha256": sha256(manifest), "n_files": len(files), "sha256": combined(files)}
    files = tree_files(directory, directory)          # unpublished bundle directories (V2 frozen weights)
    return {"manifest_sha256": None, "n_files": len(files), "sha256": combined(files)}


def bundle_sums(root: Path | None = None) -> dict[str, str]:
    root = root or paths.shared_root()
    out = {}
    for line in (root / "SHA256SUMS").read_text(encoding="utf-8").splitlines():
        if line.strip():
            digest, name = line.split(None, 1)
            out[name.strip().removeprefix("./")] = digest
    return out


def bundle_entry() -> dict:
    root = paths.shared_root()
    sums = bundle_sums(root)
    local = {}
    local.update({f"data/{k}": v for k, v in tree_files(paths.DATA_ROOT / "microlens", paths.DATA_ROOT).items()})
    clip = paths.clip_cache_dir()
    local.update({f"emb/{k}": v for k, v in tree_files(clip, clip.parent.parent).items()})
    val_ref = "seed_outputs/v2_reference/val_frozen_v2/ranks.jsonl"
    return {"SHA256SUMS": sha256(root / "SHA256SUMS"), "local_copies": local, "local_sha256": combined(local),
            "v2_val_reference": sha256(root / val_ref), "v2_test_reference": sums.get(V2_TEST_REFERENCE)}


def query_digest(path: Path, split: str) -> dict:
    table = contracts.read_queries(path, split).sort_values("query_id")
    digest = hashlib.sha256()
    for qid, history, target in zip(table["query_id"], table["history"], table["target"]):
        digest.update(f"{qid}\t{' '.join(map(str, history))}\t{int(target)}\n".encode("utf-8"))
    return {"n": int(len(table)), "content_sha256": digest.hexdigest()}


def queries_entry(splits: Iterable[str] = ("val", "test")) -> dict:
    return {split: query_digest(paths.queries_dir() / f"{split}.parquet", split) for split in splits}


def _release_path(path: Path | None) -> str:
    path = Path(path or spec.RELEASE_CONFIG).resolve()
    try:
        return str(path.relative_to(paths.REPO_ROOT)).replace("\\", "/")
    except ValueError:      # dry runs on a scratch release config
        return str(path)


def build(release: Path | None = None, *, verify_artifacts: bool = True, log=print) -> dict:
    cfg = dict(spec.load(release))
    base = spec.base_serve(cfg)
    mainline = spec.mainline_control(cfg)
    expected = spec.serve_config(cfg, mainline["seed"], base=base)
    for stage in ("user_model", "prerank", "ranker"):
        if spec.artifact_name((base.get(stage) or {}).get("path")) != spec.artifact_name(expected[stage]["path"]):
            raise spec.ChainError(f"serve.json {stage} is {base.get(stage)}, the mainline chain needs "
                                  f"{expected[stage]['path']}: switch serve.json before freezing")
    missing = spec.missing_artifacts(cfg, sorted({c["seed"] for c in cfg["controls"] if c["kind"] == "serve"}))
    if any(missing.values()):
        raise spec.ChainError(f"chain artifacts not published: {missing}")
    chains = {}
    for control in cfg["controls"]:
        if control["kind"] == "serve" and not control.get("overrides"):
            chains[control["name"]] = spec.check_chain(spec.serve_config(cfg, control["seed"], base=base))
    log("hashing configs and code")
    record = {"schema": "frozen_v3/1", "created_at": contracts.now(), "frozen": True,
              "release": {"path": _release_path(release), "config": cfg, "config_sha256": config_hash(cfg)},
              "mainline": {"seed": mainline["seed"], "serve_config_sha256": config_hash(expected),
                           "chain": spec.chain_names(cfg, mainline["seed"])},
              "chains": chains, "controls": cfg["controls"], "decision": cfg["decision"],
              "configs": config_entry(cfg), "code": code_entry()}
    log("verifying and hashing published artifacts")
    record["artifacts"] = {rel: artifact_entry(rel, verify_artifacts) for rel in artifact_dirs(cfg)}
    log("hashing data bundle and query tables")
    record["bundle"] = bundle_entry()
    record["queries"] = queries_entry()
    record["sha256"] = frozen_sha256(record)
    return record


def frozen_sha256(record: Mapping) -> str:
    """Hash of the record without volatile fields (creation time, the hash itself)."""
    body = {k: v for k, v in record.items() if k not in ("created_at", "sha256", "git_commit_at_freeze")}
    body["code"] = {k: v for k, v in body.get("code", {}).items() if k != "git_commit"}
    return hashlib.sha256(canonical(body).encode("utf-8")).hexdigest()


def write(record: Mapping, *, overwrite: bool = False) -> tuple[Path, Path]:
    targets = (output_path(), report_path())
    for target in targets:
        if target.exists() and not overwrite:
            raise FileExistsError(f"{target} exists: V3 is already frozen (configs must not change after the freeze)")
    for target in targets:
        target.parent.mkdir(parents=True, exist_ok=True)
        save_json(target, dict(record))
    return targets


def load(path: Path | None = None) -> dict:
    return json.loads(Path(path or report_path()).read_text(encoding="utf-8"))


def _diff(section: str, frozen, now, out: list[str]) -> None:
    if isinstance(frozen, Mapping) and isinstance(now, Mapping):
        for key in sorted(set(frozen) | set(now)):
            _diff(f"{section}.{key}", frozen.get(key), now.get(key), out)
    elif frozen != now:
        out.append(f"{section}: frozen {str(frozen)[:80]!r} != now {str(now)[:80]!r}")


def verify(frozen: Mapping, *, verify_artifacts: bool = True, log=print) -> list[str]:
    """Recompute every hash in a frozen record; returns the differences (empty = reproducible)."""
    cfg = frozen["release"]["config"]
    problems: list[str] = []
    release = Path(frozen["release"].get("path") or spec.RELEASE_CONFIG)
    release = release if release.is_absolute() else paths.REPO_ROOT / release
    if config_hash(spec.load(release)) != frozen["release"]["config_sha256"]:
        problems.append(f"{release.name} changed since the freeze")
    log("checking configs and code")
    now_configs = config_entry(cfg)
    _diff("configs", {k: frozen["configs"][k] for k in ("sha256", "files")},
          {k: now_configs[k] for k in ("sha256", "files")}, problems)
    _diff("configs.serve_controls", {k: v["config_sha256"] for k, v in frozen["configs"]["serve_controls"].items()},
          {k: v["config_sha256"] for k, v in now_configs["serve_controls"].items()}, problems)
    now_code = code_entry()
    if now_code["sha256"] != frozen["code"]["sha256"]:
        problems.append(f"code: src/mmrr digest {now_code['sha256'][:12]} != frozen {frozen['code']['sha256'][:12]}")
    log("re-verifying published artifacts")
    for rel, entry in frozen["artifacts"].items():
        try:
            now = artifact_entry(rel, verify_artifacts)
        except Exception as exc:  # noqa: BLE001 - a missing or corrupt artifact is a difference
            problems.append(f"artifacts.{rel}: {exc}")
            continue
        _diff(f"artifacts.{rel}", entry, now, problems)
    log("checking data bundle and query tables")
    _diff("bundle", frozen["bundle"], bundle_entry(), problems)
    _diff("queries", frozen["queries"], queries_entry(frozen["queries"].keys()), problems)
    if frozen_sha256(frozen) != frozen.get("sha256"):
        problems.append("frozen_v3.json was edited after the freeze (record hash differs)")
    return problems
