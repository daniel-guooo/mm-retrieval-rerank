"""Aligner loss experiment: in-batch InfoNCE (the frozen V3 loss) vs multi-positive SupCon.

    python scripts/v3/align_supcon.py fit  --loss supcon --seeds 2025 2026 2027
    python scripts/v3/align_supcon.py fit  --loss supcon --seeds 2025 --folds 0 1 2 3 4   # not run for the report
    python scripts/v3/align_supcon.py stats
    python scripts/v3/align_supcon.py eval --losses supcon supcon_weighted --seeds 2025 2026 2027 --save-runs

InfoNCE gives every row one positive (the sampled partner), so other known partners of the anchor that
other rows brought into the batch are pushed away as negatives. SupCon (Khosla et al. 2020, L_out) makes
each of them a positive of that row:

    loss_i = - sum_{c in P(i)} t_ic * log softmax_c((z_i . z_c) / tau - log q_c),   sum_c t_ic = 1

- P(i), direction a -> b: batch columns c with (a_i, c) in the training pairs of this version; direction
  b -> a: columns c with (c, b_i) in them. Fold k only sees the pairs of users outside fold k.
- ``supcon``: t_ic = 1 / |P(i)|. ``supcon_weighted``: t_ic proportional to w(a_i, c) / q_c, where w is the
  summed sampling weight of the pair; dividing by q_c undoes the rate at which c shows up in a batch, so the
  target approximates the conditional distribution that InfoNCE learns one sampled partner at a time (only
  approximately: the row's own sampled partner is always in the batch, and targets are normalized per row).
- Everything else is the frozen aligner's: inputs, network, pairs, sampling, logQ on every column, the mask for
  repeats of the sampled partner and for the anchor itself, optimizer, schedule, epochs and seeds.

This lives outside ``src/mmrr`` and ``configs/v3`` because ``v3-freeze --check`` pins both. ``--loss infonce``
is byte-identical to ``mmrr.v3.items.align.fit`` (tests/v3/test_align_supcon.py) and is the retrained baseline.
"""
from __future__ import annotations

import argparse
import json
import math
import time
from pathlib import Path

import numpy as np

from mmrr.artifacts import save_json, save_jsonl, sha256
from mmrr.v3 import contracts, paths
from mmrr.v3.config import config_hash, load_config, sidecar
from mmrr.v3.eval import metrics
from mmrr.v3.items import align, evaluate, features, quality
from mmrr.v3.items.behavior import TrainingBehavior, frequency, item_index, pair_weights, positive_pairs
from mmrr.v3.items.store import ItemStore

LOSSES = ("infonce", "supcon", "supcon_weighted")
NAMES = {"infonce": "aligned_infonce", "supcon": "aligned_supcon", "supcon_weighted": "aligned_supcon_weighted"}
SPLITS = {"val": 50, "val_h5": 5}


def version_name(loss: str, seed: int, base_seed: int) -> str:
    return NAMES[loss] if seed == base_seed else f"{NAMES[loss]}_s{seed}"


def partner_strength(a: np.ndarray, b: np.ndarray, weights: np.ndarray, n_items: int):
    """Dense (N, N) float32 table: summed sampling weight of each directed pair, 0 = not a known partner."""
    import torch

    strength = np.zeros((n_items, n_items), dtype=np.float32)
    np.add.at(strength, (a, b), (weights / weights.mean()).astype(np.float32))
    return torch.from_numpy(strength)


def multi_positive_loss(logits, clash, rows, cols, weights):
    """Mean over rows of -sum_c t_ic log p_ic, where the positives are the entries (rows, cols).

    ``weights`` are normalized per row to give t. Positives must not be clashes and row i's own partner is
    column i, so the loss is InfoNCE plus (own logit - weighted mean positive logit); the softmax is computed once.
    """
    import torch
    import torch.nn.functional as F

    n = len(logits)
    infonce = F.cross_entropy(logits.masked_fill(clash, float("-inf")), torch.arange(n))
    share = weights / torch.zeros(n).index_add_(0, rows, weights)[rows]
    return infonce + (logits.diagonal().sum() - (share * logits[rows, cols]).sum()) / n


def fit(dense: np.ndarray, tags: np.ndarray, n_tags: int, a: np.ndarray, b: np.ndarray, weights: np.ndarray,
        cfg: dict, seed: int, loss: str, log=None):
    """``align.fit`` with a selectable loss; same sampling, model, optimizer and random streams."""
    import torch
    import torch.nn.functional as F

    if loss not in LOSSES:
        raise ValueError(f"loss must be one of {LOSSES}")
    if len(a) == 0:
        raise ValueError("no positive pairs to train on")
    torch.set_num_threads(cfg["align_threads"])
    torch.use_deterministic_algorithms(True)
    torch.manual_seed(seed)
    generator = torch.Generator().manual_seed(seed)
    dense_t = torch.from_numpy(dense)
    tags_t = torch.from_numpy(tags)
    a_t = torch.from_numpy(a.astype(np.int64))
    b_t = torch.from_numpy(b.astype(np.int64))
    w_t = torch.from_numpy(weights / weights.sum())
    n_items = len(dense)
    q_b = np.bincount(b, weights=weights, minlength=n_items) / weights.sum()
    q_a = np.bincount(a, weights=weights, minlength=n_items) / weights.sum()
    log_qb = torch.from_numpy(np.log(np.maximum(q_b, 1e-12))).float()
    log_qa = torch.from_numpy(np.log(np.maximum(q_a, 1e-12))).float()
    strength = None if loss == "infonce" else partner_strength(a, b, weights, n_items)
    partner = None if strength is None else strength > 0

    model = align._module(dense.shape[1], n_tags, cfg)
    optimizer = torch.optim.AdamW(model.parameters(), lr=cfg["align_lr"], weight_decay=cfg["align_weight_decay"])
    batch, tau = cfg["align_batch"], cfg["align_temperature"]
    steps_per_epoch = max(1, math.ceil(len(a) / batch))
    total = steps_per_epoch * cfg["align_epochs"]
    warmup = max(1, total // 20)
    schedule = torch.optim.lr_scheduler.LambdaLR(
        optimizer, lambda s: min(1.0, (s + 1) / warmup) * (0.1 + 0.9 * 0.5 * (1 + math.cos(math.pi * s / total))))
    eye = torch.eye(batch, dtype=torch.bool)
    target = torch.arange(batch)
    history = []
    started = time.perf_counter()
    for epoch in range(cfg["align_epochs"]):
        model.train()
        draws = torch.multinomial(w_t, steps_per_epoch * batch, replacement=True, generator=generator)
        running = positives = 0.0
        for step in range(steps_per_epoch):
            pick = draws[step * batch:(step + 1) * batch]
            ia, ib = a_t[pick], b_t[pick]
            unique, inverse = torch.unique(torch.cat([ia, ib]), return_inverse=True)
            z = model(dense_t[unique], tags_t[unique])
            za, zb = z[inverse[:batch]], z[inverse[batch:]]
            sim = za @ zb.T / tau
            known = None if partner is None else partner[ia[:, None], ib[None, :]].nonzero(as_tuple=True)
            losses = []
            for side, (logits, anchor, cand, log_q) in enumerate(((sim, ia, ib, log_qb), (sim.T, ib, ia, log_qa))):
                if cfg["align_logq"]:
                    logits = logits - log_q[cand][None, :]
                clash = ((cand[None, :] == cand[:, None]) | (cand[None, :] == anchor[:, None])) & ~eye
                if known is None:
                    losses.append(F.cross_entropy(logits.masked_fill(clash, float("-inf")), target))
                    continue
                rows, cols = known if side == 0 else known[::-1]
                keep = ~clash[rows, cols]
                rows, cols = rows[keep], cols[keep]
                positives += len(rows) / (2 * batch)
                share = torch.ones(len(rows))
                if loss == "supcon_weighted":
                    pair = (anchor[rows], cand[cols]) if side == 0 else (cand[cols], anchor[rows])
                    share = strength[pair] * torch.exp(-log_q[cand[cols]])
                losses.append(multi_positive_loss(logits, clash, rows, cols, share))
            value = 0.5 * (losses[0] + losses[1])
            optimizer.zero_grad(set_to_none=True)
            value.backward()
            optimizer.step()
            schedule.step()
            running += float(value.detach())
        history.append({"epoch": epoch + 1, "loss": running / steps_per_epoch,
                        "seconds": round(time.perf_counter() - started, 1)})
        if strength is not None:
            history[-1]["positives_per_row"] = positives / steps_per_epoch
        if log:
            log(f"epoch {epoch + 1}/{cfg['align_epochs']} {json.dumps(history[-1])}")
    model.eval()
    with torch.no_grad():
        out = torch.cat([model(dense_t[s:s + 4096], tags_t[s:s + 4096]) for s in range(0, n_items, 4096)])
    vectors = F.normalize(out, dim=-1).numpy().astype(np.float32)
    return vectors, {k: v.clone() for k, v in model.state_dict().items()}, history


def training_pairs(item_ids, users, cfg: dict):
    """The aligner's directed pairs from these users, their sampling weights and the item frequencies."""
    index = item_index(item_ids)
    freq = frequency(users, index)
    a, b, kind = positive_pairs(users, index, cfg["align_window"], cfg["align_positive_pairs"],
                                cfg["align_co_occurrence_span"])
    return a, b, pair_weights(a, b, kind, freq, cfg["align_kind_weights"], cfg["align_popularity"]), freq


def run(data_root: Path, items_root: Path, cfg: dict, fold: int | None, loss: str, model_seed: int, log=None,
        behavior: TrainingBehavior | None = None) -> dict:
    """Fit one version into vectors/<name>[/fold{k}]/ (skipped if it exists); mirrors ``align.run``."""
    import torch

    name = version_name(loss, model_seed, cfg["seed"])
    target = align.vector_dir(items_root, name, fold)
    if (target / "meta.json").exists():
        return {"name": name, "fold": fold, "skipped": True}
    behavior = behavior or TrainingBehavior.load(data_root, cfg["dataset"], cfg["folds"], cfg["seed"])
    item_ids, dense, tags, n_tags = align.model_inputs(items_root, cfg)
    users = behavior.users_for(fold)
    a, b, weights, _ = training_pairs(item_ids, users, cfg)
    seed = model_seed + (0 if fold is None else fold + 1)
    vectors, state, history = fit(dense, tags, n_tags, a, b, weights, cfg, seed, loss, log=log)
    target.mkdir(parents=True, exist_ok=True)
    torch.save(state, target / "aligner.pt")
    meta = {"name": name, "source": f"aligner loss experiment ({loss}) over " + "+".join(cfg["align_inputs"]),
            **sidecar({**cfg, "align_loss": loss}), "seed": seed, "split": "train", "fold": fold,
            "l2_normalized": True, "uses_behavior": True, "train_users": len(users),
            "excluded_users": len(behavior.excluded_users(fold)), "pairs": {"total": int(len(a))},
            "history": history, "torch": torch.__version__, "aligner_sha256": sha256(target / "aligner.pt"),
            "inputs_sha256": {"train.tsv": sha256(Path(data_root) / cfg["dataset"] / "train.tsv")}}
    contracts.write_vectors(target, item_ids, vectors, meta)
    return {"name": name, "fold": fold, "skipped": False, "final_loss": history[-1]["loss"],
            "seconds": history[-1]["seconds"]}


def batch_stats(a, b, weights, freq, cfg: dict, seed: int, batches: int = 10) -> dict:
    """Who the extra positives are (a -> b direction): how many per row, and how popular, vs sampled partners."""
    from scipy import sparse

    n, size = len(freq), cfg["align_batch"]
    known = sparse.csr_matrix((weights, (a, b)), shape=(n, n))
    rng = np.random.default_rng(seed)
    per_row, sampled, extra = [], [], []
    for _ in range(batches):
        pick = rng.choice(len(a), size, p=weights / weights.sum())
        ia, ib = a[pick], b[pick]
        clash = ((ib[None, :] == ib[:, None]) | (ib[None, :] == ia[:, None])) & ~np.eye(size, dtype=bool)
        positive = (known[ia][:, ib].toarray() > 0) & ~clash
        per_row.append(positive.sum(axis=1))
        rows, cols = positive.nonzero()
        sampled.append(freq[ib])
        extra.append(freq[ib[cols[rows != cols]]])
    per_row = np.concatenate(per_row)

    def popularity(f):
        f = np.concatenate(f)
        return {"median_train_freq": float(np.median(f)), "share_freq_le_10": float((f <= 10).mean()),
                "share_freq_gt_100": float((f > 100).mean())}

    return {"batches": batches, "rows_with_extra_positives": float((per_row > 1).mean()),
            "positives_per_row_mean": float(per_row.mean()), "positives_per_row_median": float(np.median(per_row)),
            "sampled_partner": popularity(sampled), "extra_positives": popularity(extra)}


# ---------------------------------------------------------------- evaluation (validation split only)

def _hits(ranks, k: int) -> np.ndarray:
    return np.asarray([r is not None and r <= k for r in ranks], dtype=float)


def paired(base: list, variant: list, k: int, samples: int = 2000, seed: int = 2025) -> dict:
    """Recall@k difference with a bootstrap over queries; several rank lists = seeds, averaged per query."""
    a = np.mean([_hits(r, k) for r in base], axis=0)
    b = np.mean([_hits(r, k) for r in variant], axis=0)
    diff = b - a
    rng = np.random.default_rng(seed)
    boot = diff[rng.integers(0, len(diff), size=(samples, len(diff)))].mean(axis=1)
    low, high = np.quantile(boot, [0.025, 0.975])
    return {"baseline": float(a.mean()), "variant": float(b.mean()), "diff": float(diff.mean()),
            "ci_low": float(low), "ci_high": float(high)}


def compare(base: dict, variant: dict, low: np.ndarray, ks) -> dict:
    """Paired differences per seed and pooled over seeds, for all targets and for low-frequency ones."""
    def pick(ranks, mask):
        return [r for r, keep in zip(ranks, mask) if keep]

    out = {}
    for label, mask in (("all", np.ones(len(low), dtype=bool)), ("lowfreq", low)):
        for k in ks:
            row = {f"s{seed}": paired([pick(base[seed], mask)], [pick(variant[seed], mask)], k) for seed in variant}
            row["pooled"] = paired([pick(base[s], mask) for s in variant], [pick(variant[s], mask) for s in variant], k)
            out[f"{label}/Recall@{k}"] = row
    return out


def evaluate_losses(store: ItemStore, queries: Path, cfg: dict, losses: list[str], seeds: list[int],
                    out_dir: Path, baseline: str = "infonce", save_runs: bool = False,
                    runs_dir: Path | None = None) -> dict:
    """Single-route kNN on validation, same scoring as v3-items-eval (query mode max_last)."""
    ks, freq = cfg["eval_ks"], store.train_freq()
    summary = {"baseline": baseline, "query_mode": quality.MAIN_MODE, "seeds": seeds, "splits": {}}
    for split, history_len in SPLITS.items():
        qids, histories, targets = quality.holdout(queries, split)
        target_freq = np.asarray([freq[store.index(t)] for t in targets])
        ranks: dict = {}
        rows: dict = {}
        for loss in dict.fromkeys([baseline, *losses]):
            for seed in seeds:
                name = version_name(loss, seed, cfg["seed"])
                values = evaluate.target_ranks(store.vectors(name), store.item_ids, histories, targets,
                                               quality.MAIN_MODE)
                ranks.setdefault(loss, {})[seed] = values
                rows[name] = {**metrics.summarize(values, retrieval_ranks=values),
                              "buckets": evaluate.recall_by_bucket(values, target_freq, ks)}
                save_jsonl(out_dir / "ranks" / f"{name}-{split}.jsonl",
                           ({"query_id": q, "target": t, "rank": r} for q, t, r in zip(qids, targets, values)))
                if save_runs and loss != baseline:
                    low = [r for r, f in zip(values, target_freq) if f <= 10]
                    contracts.save_run_record({
                        "run_id": f"ws3-knn-{NAMES[loss]}-{quality.MAIN_MODE}-h{history_len}-s{seed}",
                        "workstream": "WS3", "split": "val", "protocol": "A", "history_len": history_len,
                        "seed": seed, "config_sha256": config_hash({**cfg, "align_loss": loss}),
                        "metrics": {**metrics.summarize(values, retrieval_ranks=values),
                                    "lowfreq_HR@10": evaluate.recall(low, 10),
                                    "lowfreq_Recall@400": evaluate.recall(low, 400)},
                        "artifact_dir": f"artifacts/ws3/vectors_{NAMES[loss]}",
                        "note": f"aligner loss experiment ({loss}), not part of the frozen V3; single-route kNN, "
                                f"query {quality.MAIN_MODE}"}, runs_dir)
        summary["splits"][split] = {
            "n": len(targets), "n_lowfreq": int((target_freq <= 10).sum()), "metrics": rows,
            f"vs_{baseline}": {loss: compare(ranks[baseline], ranks[loss], target_freq <= 10, ks)
                               for loss in losses if loss != baseline}}
    save_json(out_dir / "summary.json", summary)
    return summary


def main(argv=None):
    parser = argparse.ArgumentParser(description=__doc__.splitlines()[0])
    sub = parser.add_subparsers(dest="command", required=True)
    for name in ("fit", "stats", "eval"):
        p = sub.add_parser(name)
        p.add_argument("--config", type=Path, default=paths.CONFIG_DIR / "items.json")
        p.add_argument("--items-root", type=Path, default=paths.stage_dir("items"))
        p.add_argument("--seeds", type=int, nargs="+", default=[2025])
    fit_p, stats_p, eval_p = (sub.choices[name] for name in ("fit", "stats", "eval"))
    for p in (fit_p, stats_p):
        p.add_argument("--data-root", type=Path, default=paths.DATA_ROOT)
    fit_p.add_argument("--loss", choices=LOSSES, required=True)
    fit_p.add_argument("--folds", type=int, nargs="+", help="fold versions instead of the full one")
    eval_p.add_argument("--queries", type=Path, default=paths.queries_dir())
    eval_p.add_argument("--losses", choices=LOSSES, nargs="+", default=["supcon"])
    eval_p.add_argument("--output", type=Path, default=paths.stage_dir("items") / "eval_align_loss")
    eval_p.add_argument("--save-runs", action="store_true", help="write reports/v3/runs/ws3-knn-aligned_supcon*.json (once)")
    args = parser.parse_args(argv)
    cfg = load_config(args.config, features.SCHEMA)
    if args.command == "fit":
        behavior = TrainingBehavior.load(args.data_root, cfg["dataset"], cfg["folds"], cfg["seed"])
        for seed in args.seeds:
            for fold in args.folds or [None]:
                tag = f"{args.loss} s{seed} {'full' if fold is None else f'fold{fold}'}"
                result = run(args.data_root, args.items_root, cfg, fold, args.loss, seed, behavior=behavior,
                             log=lambda m, tag=tag: print(f"[{tag}] {m}", flush=True))
                print(json.dumps(result), flush=True)
        return
    if args.command == "stats":
        behavior = TrainingBehavior.load(args.data_root, cfg["dataset"], cfg["folds"], cfg["seed"])
        a, b, weights, freq = training_pairs(ItemStore.local(args.items_root).item_ids, behavior.users_for(None), cfg)
        print(json.dumps(batch_stats(a, b, weights, freq, cfg, args.seeds[0]), indent=2))
        return
    summary = evaluate_losses(ItemStore.local(args.items_root), args.queries, cfg, args.losses, args.seeds,
                              args.output, save_runs=args.save_runs)
    for split, part in summary["splits"].items():
        for loss, rows in part["vs_infonce"].items():
            for key, row in rows.items():
                p = row["pooled"]
                print(f"{split:7s} {loss:16s} {key:20s} {p['baseline']:.4f} -> {p['variant']:.4f} "
                      f"{100 * p['diff']:+.2f} [{100 * p['ci_low']:+.2f}, {100 * p['ci_high']:+.2f}]")


if __name__ == "__main__":
    main()
