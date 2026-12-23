"""WS3 experiment: the behaviour aligner with known partners masked out of the in-batch negatives.

The released aligner (``mmrr.v3.items.align``) masks only repeats of the correct candidate and the anchor
itself. Other videos that form a training pair with the anchor stay in the denominator as negatives. Here
they are masked too; inputs, network, pairs, sampling, seeds and optimizer are the released ones.

Which candidates count as known partners (``--partners``):
- ``directed``: row a -> candidate c is masked when (a, c) is a training pair, row b -> candidate c when
  (c, b) is one. This is the pair direction the row is trained on.
- ``both``: masked when the pair occurs in either order.
- ``none``: the released loss (control; byte-identical to ``align.fit``, see tests/v3/test_align_mask_partners.py).

Partners come from the same training pairs as the positives of that version, so ``fold{k}`` never sees fold-k
users and validation / test users are never read. This lives outside ``src/mmrr`` and ``configs/v3`` on purpose:
both are hashed in ``reports/v3/frozen_v3.json`` and ``v3-freeze --check`` must keep passing.

    python scripts/v3/align_mask_partners.py train --partners none --model-seed 2025  # control; also 2026, 2027
    python scripts/v3/align_mask_partners.py train --partners directed --model-seed 2025 --fold all
    python scripts/v3/align_mask_partners.py train --partners directed --model-seed 2026  # also 2027
    python scripts/v3/align_mask_partners.py train --partners both --model-seed 2025
    python scripts/v3/align_mask_partners.py eval --save-runs       # reports/v3/ws3-align-mask-partners.json
    python scripts/v3/align_mask_partners.py publish
"""
from __future__ import annotations

import argparse
import json
import math
import shutil
import tempfile
import time
from pathlib import Path

import numpy as np

from mmrr.artifacts import save_json, sha256
from mmrr.v3 import contracts, paths
from mmrr.v3.commands.items_align import folds_arg
from mmrr.v3.config import config_hash, load_config, sidecar
from mmrr.v3.eval import metrics
from mmrr.v3.items import align, evaluate, features, quality
from mmrr.v3.items.behavior import TrainingBehavior, frequency, item_index, pair_weights, positive_pairs
from mmrr.v3.items.store import ItemStore

PARTNERS = ("none", "directed", "both")
BASE_NAME = {"none": "aligned_v1_rerun", "directed": "aligned_mask_partners", "both": "aligned_mask_partners_both"}
SEEDS = (2025, 2026, 2027)
LOW_FREQ = 10
TOP_K = 10  # Recall@10 = HR@10, reported next to the configured eval_ks


def version_name(partners: str, model_seed: int) -> str:
    return f"{BASE_NAME[partners]}_s{model_seed}"


def known_partners(a: np.ndarray, b: np.ndarray, n_items: int, partners: str):
    """(N, N) bool table: ``table[i, j]`` = candidate j is a known partner of anchor i on the a side.

    The b side reads the same table transposed. None for the released loss.
    """
    import torch

    if partners not in PARTNERS:
        raise ValueError(f"partners must be one of {PARTNERS}")
    if partners == "none":
        return None
    table = torch.zeros((n_items, n_items), dtype=torch.bool)
    a_t, b_t = torch.from_numpy(a.astype(np.int64)), torch.from_numpy(b.astype(np.int64))
    table[a_t, b_t] = True
    if partners == "both":
        table[b_t, a_t] = True
    return table


def batch_masks(ia, ib, partners):
    """Masked (row, candidate) cells for a -> b and b -> a, and how many of them are masked only as partners."""
    import torch

    eye = torch.eye(len(ia), dtype=torch.bool)
    known = None if partners is None else partners[ia[:, None], ib]
    masks, extra = [], []
    for anchor, cand, partner in ((ia, ib, known), (ib, ia, None if known is None else known.T.contiguous())):
        clash = ((cand[None, :] == cand[:, None]) | (cand[None, :] == anchor[:, None])) & ~eye
        if partner is None:
            extra.append(0)
        else:
            added = partner & ~clash & ~eye
            extra.append(int(torch.count_nonzero(added)))
            clash = clash | added
        masks.append(clash)
    return masks, extra


def fit(dense, tags, n_tags, a, b, weights, cfg, seed, partners="none", threads=None, log=None):
    """``align.fit`` with the partner mask; same random draws, so equal seeds see equal batches and dropout."""
    import torch
    import torch.nn.functional as F

    if len(a) == 0:
        raise ValueError("no positive pairs to train on")
    torch.set_num_threads(threads or cfg["align_threads"])
    torch.use_deterministic_algorithms(True)
    torch.manual_seed(seed)
    generator = torch.Generator().manual_seed(seed)
    dense_t, tags_t = torch.from_numpy(dense), torch.from_numpy(tags)
    a_t, b_t = torch.from_numpy(a.astype(np.int64)), torch.from_numpy(b.astype(np.int64))
    w_t = torch.from_numpy(weights / weights.sum())
    n_items = len(dense)
    q_b = np.bincount(b, weights=weights, minlength=n_items) / weights.sum()
    q_a = np.bincount(a, weights=weights, minlength=n_items) / weights.sum()
    log_qb = torch.from_numpy(np.log(np.maximum(q_b, 1e-12))).float()
    log_qa = torch.from_numpy(np.log(np.maximum(q_a, 1e-12))).float()
    known = known_partners(a, b, n_items, partners)

    model = align._module(dense.shape[1], n_tags, cfg)
    optimizer = torch.optim.AdamW(model.parameters(), lr=cfg["align_lr"], weight_decay=cfg["align_weight_decay"])
    batch, tau = cfg["align_batch"], cfg["align_temperature"]
    steps_per_epoch = max(1, math.ceil(len(a) / batch))
    total = steps_per_epoch * cfg["align_epochs"]
    warmup = max(1, total // 20)
    schedule = torch.optim.lr_scheduler.LambdaLR(
        optimizer, lambda s: min(1.0, (s + 1) / warmup) * (0.1 + 0.9 * 0.5 * (1 + math.cos(math.pi * s / total))))
    target = torch.arange(batch)
    history = []
    started = time.perf_counter()
    for epoch in range(cfg["align_epochs"]):
        model.train()
        draws = torch.multinomial(w_t, steps_per_epoch * batch, replacement=True, generator=generator)
        running, masked = 0.0, np.zeros(2)
        for step in range(steps_per_epoch):
            pick = draws[step * batch:(step + 1) * batch]
            ia, ib = a_t[pick], b_t[pick]
            unique, inverse = torch.unique(torch.cat([ia, ib]), return_inverse=True)
            z = model(dense_t[unique], tags_t[unique])
            za, zb = z[inverse[:len(pick)]], z[inverse[len(pick):]]
            sim = za @ zb.T / tau
            masks, extra = batch_masks(ia, ib, known)
            losses = []
            for logits, cand, log_q, mask in ((sim, ib, log_qb, masks[0]), (sim.T, ia, log_qa, masks[1])):
                if cfg["align_logq"]:
                    logits = logits - log_q[cand][None, :]
                losses.append(F.cross_entropy(logits.masked_fill(mask, float("-inf")), target))
            loss = 0.5 * (losses[0] + losses[1])
            optimizer.zero_grad(set_to_none=True)
            loss.backward()
            optimizer.step()
            schedule.step()
            running += float(loss.detach())
            masked += extra
        history.append({"epoch": epoch + 1, "loss": running / steps_per_epoch,
                        "masked_partners_per_row": [float(m) for m in masked / (steps_per_epoch * batch)],
                        "seconds": round(time.perf_counter() - started, 1)})
        if log:
            log(f"epoch {epoch + 1}/{cfg['align_epochs']} loss {history[-1]['loss']:.4f} masked/row "
                f"{history[-1]['masked_partners_per_row']} ({history[-1]['seconds']}s)")
    model.eval()
    with torch.no_grad():
        out = torch.cat([model(dense_t[s:s + 4096], tags_t[s:s + 4096]) for s in range(0, n_items, 4096)])
    vectors = F.normalize(out, dim=-1).numpy().astype(np.float32)
    return vectors, {k: v.clone() for k, v in model.state_dict().items()}, history


def variant_config(cfg: dict, partners: str) -> dict:
    """Config written into sidecars and run records: the released one plus the mask, unless it is the control."""
    return dict(cfg) if partners == "none" else {**cfg, "align_mask_partners": partners}


def run(data_root, items_root, cfg, fold, partners, model_seed, threads=None, behavior=None, log=None) -> dict:
    """Fit one version into ``vectors/<name>_s<seed>[/fold{k}]``; skips a version that is already complete."""
    import torch

    name = version_name(partners, model_seed)
    target = align.vector_dir(items_root, name, fold)
    if (target / "meta.json").exists():
        return {"name": name, "fold": fold, "skipped": True, "path": str(target)}
    behavior = behavior or TrainingBehavior.load(data_root, cfg["dataset"], cfg["folds"], cfg["seed"])
    item_ids, dense, tags, n_tags = align.model_inputs(items_root, cfg)
    index = item_index(item_ids)
    users = behavior.users_for(fold)
    a, b, kind = positive_pairs(users, index, cfg["align_window"], cfg["align_positive_pairs"],
                                cfg["align_co_occurrence_span"])
    weights = pair_weights(a, b, kind, frequency(users, index), cfg["align_kind_weights"], cfg["align_popularity"])
    seed = model_seed + (0 if fold is None else fold + 1)
    vectors, state, history = fit(dense, tags, n_tags, a, b, weights, cfg, seed, partners, threads, log)
    target.mkdir(parents=True, exist_ok=True)
    torch.save(state, target / "aligner.pt")
    excluded = sorted(behavior.excluded_users(fold))
    meta = {"name": name, "source": f"aligned_v1 recipe, known partners masked: {partners}",
            **sidecar(variant_config(cfg, partners)), "seed": seed, "split": "train", "fold": fold,
            "l2_normalized": True, "uses_behavior": True, "threads": threads or cfg["align_threads"],
            "train_users": len(users), "excluded_users": len(excluded),
            "excluded_users_sha256": align._users_digest(excluded), "pairs": {"total": int(len(a))},
            "history": history, "aligner_sha256": sha256(target / "aligner.pt"),
            "inputs_sha256": {"train.tsv": sha256(Path(data_root) / cfg["dataset"] / "train.tsv"),
                              "item_table.parquet": sha256(Path(items_root) / "item_table.parquet")}}
    contracts.write_vectors(target, item_ids, vectors, meta)
    return {"name": name, "fold": fold, "skipped": False, "path": str(target),
            "final_loss": history[-1]["loss"], "seconds": history[-1]["seconds"]}


# ---------------------------------------------------------------- evaluation
def bootstrap_mean(diff: np.ndarray, samples: int = 2000, seed: int = 2025) -> dict:
    """Mean of per-query differences with a 95% bootstrap interval over queries.

    Resampling n queries with replacement is a multinomial draw over the distinct values, which keeps
    40,000-query comparisons cheap.
    """
    values, counts = np.unique(diff, return_counts=True)
    draws = np.random.default_rng(seed).multinomial(len(diff), counts / len(diff), size=samples)
    low, high = np.quantile(draws @ values / len(diff), [0.025, 0.975])
    return {"diff": float(np.mean(diff)), "ci_low": float(low), "ci_high": float(high), "n": int(len(diff))}


def hits(ranks, k: int) -> np.ndarray:
    return np.asarray([r is not None and r <= k for r in ranks], dtype=float)


def compare(base: dict, variant: dict, target_freq: np.ndarray, ks) -> dict:
    """Seed-paired differences (variant - base): per seed, averaged over seeds, and by target frequency."""
    out = {}
    names = np.asarray([evaluate.bucket_of(int(f)) for f in target_freq])
    groups = {**{name: names == name for name, _, _ in evaluate.FREQ_BUCKETS}, f"<={LOW_FREQ}": target_freq <= LOW_FREQ}
    for k in ks:
        diffs = np.stack([hits(variant[s], k) - hits(base[s], k) for s in sorted(variant)])
        mean = diffs.mean(axis=0)
        out[f"Recall@{k}"] = {
            "per_seed": {str(s): evaluate.paired_recall_bootstrap(base[s], variant[s], k)
                         for s in sorted(variant)},
            "seed_mean": bootstrap_mean(mean),
            "buckets": {g: bootstrap_mean(mean[mask]) for g, mask in groups.items() if mask.any()}}
    return out


def trained_seeds(items_root, partners: str, seeds) -> list[int]:
    return [s for s in seeds if (align.vector_dir(items_root, version_name(partners, s), None) / "meta.json").exists()]


def eval_holdout(store, queries_dir, cfg, seeds: dict, splits) -> tuple[dict, dict]:
    """``seeds``: partners -> model seeds; the control ("none") must cover every seed of the variants."""
    ks, freq = (TOP_K, *cfg["eval_ks"]), store.train_freq()
    summary, kept = {}, {}
    for split in splits:
        _, histories, targets = quality.holdout(queries_dir, split)
        target_freq = np.asarray([freq[store.index(t)] for t in targets])
        ranks = {p: {s: evaluate.target_ranks(store.vectors(version_name(p, s)), store.item_ids, histories, targets,
                                              quality.MAIN_MODE) for s in seeds[p]} for p in seeds}
        summary[split] = {
            "recall": {p: {str(s): {**{f"Recall@{k}": evaluate.recall(r, k) for k in ks},
                                    "buckets": evaluate.recall_by_bucket(r, target_freq, ks)}
                           for s, r in ranks[p].items()} for p in ranks},
            "vs_control": {p: compare(ranks["none"], ranks[p], target_freq, ks) for p in ranks if p != "none"}}
        kept[split] = (ranks, target_freq)
    return summary, kept


def eval_folds(store, base_store, queries_dir, cfg, partners: str, model_seed: int, folds) -> dict:
    """Fold-k vectors on the last position of fold-k training users (unseen by that version), vs aligned_v1."""
    ks = (TOP_K, *cfg["eval_ks"])
    out, pooled = {}, {k: [] for k in ks}
    for fold in folds:
        _, histories, targets = quality.fold_holdout(queries_dir, fold)
        base, variant = (evaluate.target_ranks(V, store.item_ids, histories, targets, quality.MAIN_MODE)
                         for V in (base_store.vectors("aligned_v1", fold),
                                   store.vectors(version_name(partners, model_seed), fold)))
        out[f"fold{fold}"] = {"n": len(targets)}
        for k in ks:
            diff = hits(variant, k) - hits(base, k)
            pooled[k].append(diff)
            out[f"fold{fold}"][f"Recall@{k}"] = {"control": evaluate.recall(base, k),
                                                 "variant": evaluate.recall(variant, k), **bootstrap_mean(diff)}
    return {"per_fold": out, "pooled": {f"Recall@{k}": bootstrap_mean(np.concatenate(pooled[k])) for k in ks}}


def save_runs(kept: dict, cfg: dict, runs_dir=None) -> list[str]:
    written = []
    for split, (ranks, target_freq) in kept.items():
        history_len = 5 if split.endswith("_h5") else 50
        for partners, by_seed in ranks.items():
            if partners == "none":
                continue
            for seed, values in by_seed.items():
                low = [r for r, f in zip(values, target_freq) if f <= LOW_FREQ]
                summary = metrics.summarize(values, retrieval_ranks=values)
                summary["lowfreq_HR@10"] = evaluate.recall(low, 10)
                summary["lowfreq_Recall@400"] = evaluate.recall(low, 400)
                record = {"run_id": f"ws3-knn-{BASE_NAME[partners]}-{quality.MAIN_MODE}-h{history_len}-s{seed}",
                          "workstream": "WS3", "split": "val", "protocol": "A", "history_len": history_len,
                          "seed": seed, "metrics": summary,
                          "config_sha256": config_hash(variant_config(cfg, partners)),
                          "artifact_dir": f"artifacts/ws3/vectors_{BASE_NAME[partners]}/s{seed}",
                          "note": f"experiment, not in the mainline: aligner with known partners masked ({partners}); "
                                  f"single-route kNN, query {quality.MAIN_MODE}"}
                written.append(str(contracts.save_run_record(record, runs_dir)))
    return written


# ---------------------------------------------------------------- commands
def cmd_train(args, cfg):
    behavior = TrainingBehavior.load(args.data_root, cfg["dataset"], cfg["folds"], cfg["seed"])
    for fold in folds_arg(args.fold, cfg["folds"]):
        label = f"{version_name(args.partners, args.model_seed)}/{'full' if fold is None else f'fold{fold}'}"
        result = run(args.data_root, args.items_root, cfg, fold, args.partners, args.model_seed, args.threads, behavior,
                     log=lambda m, label=label: print(f"[{label}] {m}", flush=True))
        print(json.dumps(result), flush=True)


def cmd_eval(args, cfg):
    store = ItemStore.local(args.items_root)
    seeds = {p: trained_seeds(args.items_root, p, args.seeds) for p in args.variants}
    print(f"versions found: {seeds}", flush=True)
    summary, kept = eval_holdout(store, args.queries, cfg, seeds, args.splits)
    masked = {p: {str(s): store.vector_meta(version_name(p, s))["history"][-1]["masked_partners_per_row"]
                  for s in seeds[p]} for p in seeds if p != "none"}
    summary = {"config_sha256": config_hash(cfg), "query": quality.MAIN_MODE, "seeds": seeds,
               "masked_partners_per_row_last_epoch": masked, "holdout": summary}
    if args.folds:
        summary["cross_fit"] = eval_folds(store, ItemStore.published(), args.queries, cfg, "directed", args.seeds[0],
                                          args.folds)
    if args.save_runs:
        summary["run_records"] = save_runs(kept, cfg)
    save_json(args.output, summary)
    print(json.dumps(summary, indent=2))


def cmd_publish(args, cfg):
    """``vectors_<name>/s<seed>[/fold{k}]`` in the shared store; aligned_v1 (vectors_aligned) is not touched."""
    for partners in ("directed", "both"):
        seeds = trained_seeds(args.items_root, partners, args.seeds)
        if not seeds:
            continue
        with tempfile.TemporaryDirectory() as tmp:
            stage = Path(tmp) / "stage"
            for seed in seeds:
                shutil.copytree(align.vector_dir(args.items_root, version_name(partners, seed), None),
                                stage / f"s{seed}")
            target = contracts.publish(stage, "WS3", f"vectors_{BASE_NAME[partners]}",
                                       f"experiment, not in the mainline: aligned_v1 recipe, known partners masked "
                                       f"({partners}); s<seed>/ is the full version, fold{{k}}/ excludes fold-k users")
        contracts.verify_published(target)
        print(json.dumps({"path": str(target), "seeds": seeds}))


def main(argv=None):
    parser = argparse.ArgumentParser(description=__doc__.split("\n")[0])
    parser.add_argument("--config", type=Path, default=paths.CONFIG_DIR / "items.json")
    parser.add_argument("--data-root", type=Path, default=paths.DATA_ROOT)
    parser.add_argument("--items-root", type=Path, default=paths.stage_dir("items"))
    sub = parser.add_subparsers(dest="command", required=True)
    p = sub.add_parser("train")
    p.add_argument("--partners", choices=PARTNERS, default="directed")
    p.add_argument("--model-seed", type=int, default=SEEDS[0])
    p.add_argument("--fold", default="full", help="all | full | 0..4 (comma separated)")
    p.add_argument("--threads", type=int, default=None, help="default: align_threads of the config")
    p = sub.add_parser("eval")
    p.add_argument("--queries", type=Path, default=paths.queries_dir())
    p.add_argument("--variants", nargs="+", choices=PARTNERS, default=list(PARTNERS))
    p.add_argument("--seeds", nargs="+", type=int, default=list(SEEDS))
    p.add_argument("--splits", nargs="+", choices=("val", "val_h5"), default=["val", "val_h5"])
    p.add_argument("--folds", nargs="*", type=int, default=list(range(5)))
    p.add_argument("--save-runs", action="store_true")
    p.add_argument("--output", type=Path, default=paths.REPORT_DIR / "ws3-align-mask-partners.json",
                   help="every number quoted in the report")
    p = sub.add_parser("publish")
    p.add_argument("--seeds", nargs="+", type=int, default=list(SEEDS))
    args = parser.parse_args(argv)
    cfg = load_config(args.config, features.SCHEMA)
    {"train": cmd_train, "eval": cmd_eval, "publish": cmd_publish}[args.command](args, cfg)


if __name__ == "__main__":
    main()
