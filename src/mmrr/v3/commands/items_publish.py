"""v3-items-publish: copy finished WS3 outputs to $MMRR_SHARED_ROOT/artifacts/ws3/<name>/."""
from __future__ import annotations

import json
import shutil
import tempfile
from pathlib import Path

from mmrr.v3 import contracts, paths
from mmrr.v3.commands.items_build import add_common

NAME = "v3-items-publish"
HELP = "WS3: publish item_table, hashtags, vectors_clip, vectors_aligned, semantic_ids(_clip)"

NOTES = {
    "item_table": "item_table.parquet: item_id, row (0 PAD, 1 UNKNOWN), title, hashtags, train_freq(_fold{k}), ...",
    "hashtags": "vocab.json (0 = UNK, tags in >= 5 videos), bow.npz binary CSR (N, V), item_ids.npy",
    "vectors_clip": "text_clip/, cover_clip/, fusion_clip/ (V2 content route), 512-d, no behaviour, no folds",
    "vectors_aligned": "aligned_v1: 128-d behaviour-aligned; full at root, fold{k}/ excludes fold-k users",
    "semantic_ids": "aligned_v1 RQ-KMeans 3x256 codes; full at root, fold{k}/ from fold-k vectors",
    "semantic_ids_clip": "clip_v1 RQ-KMeans 3x256 codes over fusion_clip (content only, no folds needed)",
}


def add_arguments(p):
    add_common(p)
    p.add_argument("--only", nargs="*", default=list(NOTES))
    p.add_argument("--skip-existing", action="store_true")


def stage(items_root: Path, name: str, scratch: Path) -> Path:
    if name == "item_table":
        target = scratch / name
        target.mkdir()
        for file in ("item_table.parquet", "item_table.meta.json"):
            shutil.copy2(items_root / file, target / file)
        return target
    if name == "hashtags":
        return items_root / "hashtags"
    if name == "vectors_clip":
        target = scratch / name
        for sub in ("text_clip", "cover_clip", "fusion_clip"):
            shutil.copytree(items_root / "vectors" / sub, target / sub)
        return target
    if name == "vectors_aligned":
        return items_root / "vectors" / "aligned_v1"
    if name == "semantic_ids":
        return items_root / "semantic_ids" / "aligned_v1"
    if name == "semantic_ids_clip":
        return items_root / "semantic_ids" / "clip_v1"
    raise KeyError(name)


def run(args):
    items_root = Path(args.items_root)
    done = {}
    with tempfile.TemporaryDirectory() as tmp:
        for name in args.only:
            target = paths.artifact_dir("WS3", name)
            if target.exists() and args.skip_existing:
                done[name] = {"path": str(target), "skipped": True}
                continue
            published = contracts.publish(stage(items_root, name, Path(tmp)), "WS3", name, NOTES[name])
            contracts.verify_published(published)
            done[name] = {"path": str(published), "skipped": False}
    print(json.dumps(done, indent=2))
