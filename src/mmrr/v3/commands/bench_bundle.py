"""v3-bench-bundle: one tar with everything ``v3-benchmark --v2-baseline`` needs on another machine.

    python scripts/pipeline.py v3-bench-bundle            # -> $MMRR_SHARED_ROOT/release/v3_bench_bundle.tar (+ .sha256)

Final latency is measured on the machine of the V2 numbers (design doc 12.4). The bundle follows the frozen
record (reports/v3/frozen_v3.json): the mainline's WS4 / WS5 / WS6 artifacts, the WS3 item artifacts, the V2
frozen weights, the MicroLens splits and the CLIP cache, laid out as a shared root plus data and output roots:

    shared/artifacts/...   shared/seed_outputs/v2_frozen_models/...   data/microlens/...   outputs/emb/clip-vit-b32/...

On the target machine (repository at the frozen commit, Python environment installed):

    MMRR_SHARED_ROOT=<x>/shared MMRR_DATA_ROOT=<x>/data MMRR_OUTPUT_ROOT=<x>/outputs
    python scripts/pipeline.py v3-prepare-queries
    python scripts/pipeline.py v3-benchmark --v2-baseline
"""
from __future__ import annotations

import json
import tarfile
from pathlib import Path

from mmrr.artifacts import sha256
from mmrr.v3 import paths

NAME = "v3-bench-bundle"
HELP = "pack the frozen mainline's artifacts, V2 weights, data and CLIP cache for a latency run elsewhere"


def add_arguments(p):
    p.add_argument("--frozen", type=Path, help="default reports/v3/frozen_v3.json")
    p.add_argument("--output", type=Path, help="default $MMRR_SHARED_ROOT/release/v3_bench_bundle.tar")


def skip(artifact: str, relative: str) -> bool:
    """Files serving never opens: WS4 fold models (serving loads full/ and does not verify the directory) and
    WS5 cross-fitted training / validation scores (serving loads model_full.pt only). WS3 and WS6 directories
    are verified as a whole when loaded, so they ship complete."""
    if artifact.startswith("artifacts/ws4/"):
        return relative.startswith("fold") or relative == "MANIFEST.json"
    if artifact.startswith("artifacts/ws5/"):
        return relative.startswith(("train/", "val/", "model_fold")) or relative == "MANIFEST.json"
    return False


def members(frozen: dict) -> list[tuple[Path, str]]:
    """(source, name in the tar) for every file the mainline benchmark reads."""
    shared = paths.shared_root()
    chain = [f"artifacts/{name}" for name in frozen["mainline"]["chain"].values()]
    ws3 = [rel for rel in frozen["artifacts"] if rel.startswith("artifacts/ws3/")]
    v2 = [rel for rel in frozen["artifacts"] if rel.startswith("seed_outputs/v2_frozen_models")]
    out = []
    for rel in chain + ws3 + v2:
        root = shared / rel
        for path in sorted(root.rglob("*")):
            relative = path.relative_to(root).as_posix()
            if path.is_file() and not skip(rel, relative):
                out.append((path, f"shared/{rel}/{relative}"))
    data = paths.DATA_ROOT / "microlens"
    out += [(p, f"data/microlens/{p.relative_to(data).as_posix()}") for p in sorted(data.rglob("*")) if p.is_file()]
    clip = paths.clip_cache_dir()
    out += [(p, f"outputs/emb/clip-vit-b32/microlens/{p.relative_to(clip).as_posix()}")
            for p in sorted(clip.rglob("*")) if p.is_file()]
    return out


def run(args):
    from mmrr.v3.release import freeze

    frozen = freeze.load(args.frozen)
    target = args.output or paths.shared_root() / "release" / "v3_bench_bundle.tar"
    target.parent.mkdir(parents=True, exist_ok=True)
    files = members(frozen)
    partial = target.with_name(target.name + ".partial")
    with tarfile.open(partial, "w") as tar:
        listing = {"frozen_sha256": frozen["sha256"], "git_commit": frozen["code"]["git_commit"],
                   "files": len(files), "commands": [
                       "python scripts/pipeline.py v3-prepare-queries",
                       "python scripts/pipeline.py v3-benchmark --v2-baseline"]}
        info = tarfile.TarInfo("BUNDLE.json")
        payload = json.dumps(listing, indent=2).encode("utf-8")
        info.size = len(payload)
        import io

        tar.addfile(info, io.BytesIO(payload))
        for source, name in files:
            tar.add(source, arcname=name, recursive=False)
    partial.rename(target)
    digest = sha256(target)
    target.with_name(target.name + ".sha256").write_text(f"{digest}  {target.name}\n", encoding="utf-8")
    size_mb = target.stat().st_size / 2 ** 20
    print(json.dumps({"bundle": str(target), "sha256": digest, "size_mb": round(size_mb, 1), "files": len(files),
                      "frozen_sha256": frozen["sha256"], "git_commit": frozen["code"]["git_commit"]}, indent=2))
