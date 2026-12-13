"""MicroLens final-project entry points. GPU dependencies are loaded only when needed."""
from __future__ import annotations

import argparse
import sys
import csv
import json
import math
import statistics
from collections import Counter
from pathlib import Path

from mmrr.artifacts import (
    atomic_path, load_json, output_lock, require_new, save_json, save_jsonl, sha256, verified_sidecar,
)
from mmrr.io import read_jsonl
from mmrr.models.qwen_prompt import TEMPLATES
from mmrr.models.qwen_scorer import DEFAULT_QWEN
from mmrr.multiroute import V2_METHODS
from mmrr.paths import DATA_ROOT, OUTPUT_ROOT, REPO_ROOT, emb_dir
from mmrr.v2_config import load_config

QWEN_REVISION = "66285546d2b821cf421d4f5eb2576359d3770cd3"
DATASET = "microlens"
V2_CONFIG = REPO_ROOT / "configs" / "v2" / "e1.json"
E2_CONFIG = REPO_ROOT / "configs" / "v2" / "e2.json"


def positive(value):
    n = int(value)
    if n < 1:
        raise argparse.ArgumentTypeError("must be positive")
    return n


def positive_float(value):
    n = float(value)
    if not math.isfinite(n) or n <= 0:
        raise argparse.ArgumentTypeError("must be finite and positive")
    return n


def nonnegative_float(value):
    n = float(value)
    if not math.isfinite(n) or n < 0:
        raise argparse.ArgumentTypeError("must be finite and non-negative")
    return n


def fraction(value):
    n = nonnegative_float(value)
    if n > 1:
        raise argparse.ArgumentTypeError("must be in [0,1]")
    return n


def preflight(args):
    from importlib.metadata import PackageNotFoundError, version

    files = [DATA_ROOT / DATASET / filename for filename in
             ("train.tsv", "val.tsv", "test.tsv", "Microlens_titles.csv", "images")]
    missing = [str(path) for path in files if not path.exists()]
    versions = {}
    for package in ("numpy", "pillow", "torch", "torchvision", "transformers",
                    "peft", "accelerate", "qwen-vl-utils"):
        try:
            versions[package] = version(package)
        except PackageNotFoundError:
            versions[package] = None
    info = {"data_root": str(DATA_ROOT), "output_root": str(OUTPUT_ROOT),
            "dependencies": versions, "missing_data": missing}
    if args.gpu:
        import torch

        info.update({
            "cuda_available": torch.cuda.is_available(), "cuda_runtime": torch.version.cuda,
            "visible_gpu_count": torch.cuda.device_count(),
        })
        if torch.cuda.is_available():
            info.update({"gpu": torch.cuda.get_device_name(),
                         "gpu_memory_bytes": torch.cuda.get_device_properties(0).total_memory,
                         "bf16": torch.cuda.is_bf16_supported()})
    print(json.dumps(info, indent=2, ensure_ascii=False))
    if missing or (args.gpu and (info["visible_gpu_count"] != 1 or not all(versions.values()))):
        raise SystemExit("Preflight failed: check the data root, dependencies and visible GPU")


def candidates(args):
    from mmrr.prepare import export_behavior_candidates, export_candidates

    inputs = (args.dataset, args.split, args.cache, args.output, args.k, args.batch_size, args.max_users)
    v2_options = args.v2_config or args.two_tower or args.video_embeddings or args.tower_quota
    if args.retriever in V2_METHODS:
        from mmrr.retrieval_v2 import export_v2_candidates

        if args.behavior_train_manifest or args.clip_manifest or args.sequence_model:
            raise ValueError("V2 evaluates live CLIP and behavior fitted on the full training split")
        count = export_v2_candidates(args.dataset, args.split, args.cache, args.output,
                                     load_config(args.v2_config or V2_CONFIG), method=args.retriever, k=args.k,
                                     batch_size=args.batch_size, max_users=args.max_users, checkpoint=args.two_tower,
                                     embeddings=args.video_embeddings, benchmark_users=args.benchmark_users,
                                     threads=args.threads, tower_quota=args.tower_quota)
    elif v2_options:
        raise ValueError("V2 config and tower artifacts require a V2 retriever")
    elif args.retriever == "clip":
        if args.behavior_train_manifest or args.clip_manifest or args.sequence_model or args.benchmark_users:
            raise ValueError("Behavior, SASRec, CLIP replay and timing options require a behavior retriever")
        count = export_candidates(*inputs)
    else:
        count = export_behavior_candidates(*inputs, retriever=args.retriever,
                                           train_manifest=args.behavior_train_manifest, clip_manifest=args.clip_manifest,
                                           sequence_model=args.sequence_model, benchmark_users=args.benchmark_users)
    print(f"Saved {count} candidate lists to {args.output}")


def prepare(args):
    from mmrr.prepare import prepare_training

    count = prepare_training(args.dataset, args.manifest, args.cache, args.output, args.seed,
                             args.negatives, args.rank_low, args.rank_high)
    print(f"Saved matched training examples for {count} users to {args.output}")


def fit_ranker(args):
    from mmrr.ranker import fit_ranker as fit

    fit(args.dataset, args.cache, args.clip_manifest, args.output,
        folds=args.folds, seed=args.seed, rounds=args.rounds, threads=args.threads, training_k=args.training_k)
    print(f"Saved LightGBM model to {args.output}")


def prepare_interest_training(args):
    from mmrr.ranker_v2 import load_interest_config, prepare_interest_training as prepare

    prepare(args.dataset, args.cache, args.clip_manifest, args.output, load_interest_config(args.config),
            retrieval_towers=args.retrieval_towers, tower_quota=args.tower_quota)


def fit_interest_ranker(args):
    from mmrr.ranker_v2 import fit_interest_ranker as fit, load_interest_config

    fit(args.dataset, args.cache, args.training, args.output, load_interest_config(args.config),
        threads=args.threads, objective=args.objective, towers=args.towers, semantic_cache=args.semantic_cache,
        cover_channels=args.cover_channels)


def build_cover_features(args):
    from mmrr.cover_features import build_cover_features as build

    meta = build(args.dataset, args.cache, args.archive, args.output, width=args.width, seed=args.seed)
    print(json.dumps({key: meta[key] for key in ("n_items", "n_generated", "n_present", "ocr_texts_filtered")}, indent=2))


def fit_sequence(args):
    from mmrr.sequence import fit_sequence as fit

    fit(args.dataset, args.cache, args.output, epochs=args.epochs, seed=args.seed,
        threads=args.threads, batch_size=args.batch_size, device=args.device)


def prepare_prefixes(args):
    from mmrr.data.prefixes import export_prefixes

    config = load_config(args.config)
    count = export_prefixes(args.dataset, args.output, folds=config["folds"], seed=config["seed"],
                            history_length=config["history_length"])
    print(f"Saved {count} training prefixes to {args.output}")


def fit_two_tower(args):
    from mmrr.tower import fit_two_tower as fit

    fit(args.dataset, args.cache, args.output, load_config(args.config), threads=args.threads, device=args.device,
        holdout_fold=args.holdout_fold)


def export_video_embeddings(args):
    from mmrr.tower import export_video_embeddings as export

    export(args.dataset, args.cache, args.two_tower, args.output, batch_size=args.batch_size, threads=args.threads)


def prepare_shortlist_training(args):
    from mmrr.shortlist_training import prepare_shortlist_training as prepare

    prepare(args.dataset, args.cache, args.clip_manifest, args.output, k=args.k,
            folds=args.folds, inner_folds=args.inner_folds, seed=args.seed,
            rounds=args.rounds, threads=args.threads)


def rank(args):
    inputs = (args.dataset, args.cache, args.manifest, args.ranker, args.output)
    if args.ranker_type == "interest":
        from mmrr.ranker_v2 import rank_interest_manifest

        if args.allow_larger_budget:
            raise ValueError("Interest ranker evaluation uses its training candidate budget")
        rank_interest_manifest(*inputs, benchmark_users=args.benchmark_users, batch_size=args.batch_size,
                               threads=args.threads, towers=args.towers)
    else:
        from mmrr.ranker import rank_manifest

        if args.towers is not None:
            raise ValueError("Tower ranking features require --ranker-type interest")
        rank_manifest(*inputs, benchmark_users=args.benchmark_users, allow_larger_budget=args.allow_larger_budget)
    print(args.output / "scores.jsonl")


def benchmark_hybrid(args):
    from mmrr.ranker import benchmark_hybrid as run

    require_new(args.output)
    if args.warmup < 0:
        raise ValueError("Warmup must be nonnegative")
    result = run(args.dataset, args.cache, args.ranker, args.k, sequence_model=args.sequence_model,
                 users=args.users, warmup=args.warmup, seed=args.seed)
    save_json(args.output, result, meta=True)
    print(json.dumps(result, indent=2))


def recommendation_pipeline(args):
    from mmrr.recommend_v2 import load_pipeline
    from mmrr.retrieval_v2 import validate_tower_quota

    validate_tower_quota(args.tower_quota, args.k)

    if args.towers is not None and args.interest_ranker is None:
        raise ValueError("Ranking feature towers require an interest ranker")
    if args.retriever == "v2-hybrid" and (args.two_tower is not None or args.video_embeddings is not None
                                          or args.tower_quota):
        raise ValueError("Retrieval tower paths require --retriever hybrid-two-tower")
    return load_pipeline(args.dataset, args.cache, load_config(args.v2_config), checkpoint=args.two_tower,
                         index=args.video_embeddings, interest=args.interest_ranker, towers=args.towers,
                         lightgbm=args.lightgbm, threshold=args.near_duplicate_threshold, window=args.slate_window,
                         threads=args.threads, retriever=args.retriever, tower_quota=args.tower_quota)


def recommend_v2(args):
    response = recommendation_pipeline(args).recommend(args.request_id, args.history, args.k, args.show)
    print(json.dumps(response, ensure_ascii=False, indent=2))


def benchmark_v2(args):
    from mmrr.recommend_v2 import benchmark_requests

    require_new(args.output)
    results = benchmark_requests(args.dataset, recommendation_pipeline(args), k=args.k, show=args.show,
                                 users=args.users, warmup=args.warmup, seed=args.seed)
    save_json(args.output, {**results, "threads": args.threads}, meta=True)
    print(json.dumps(results, indent=2))


def rerank_slate(args):
    from mmrr.slate import export_slates

    export_slates(args.dataset, args.cache, args.manifest, args.scores, args.output,
                  k=args.show, threshold=args.near_duplicate_threshold, window=args.slate_window)


def shortlist(args):
    from mmrr.eval.experiment import ranked_shortlist

    rows, meta = _load_manifest(args.manifest)
    scores = verified_sidecar(args.scores)
    if scores["candidate_sha256"] != meta["manifest_sha256"]:
        raise ValueError("Shortlist scores came from a different candidate manifest")
    sidecar = args.output.with_suffix(".meta.json")
    require_new(args.output, sidecar)
    count = save_jsonl(args.output, ranked_shortlist(rows, read_jsonl(args.scores), args.k))
    save_json(sidecar, {
        "dataset": meta["dataset"], "split": meta["split"], "method": "reranked_shortlist",
        "k": args.k, "n_users": count, "n_users_total": meta.get("n_users_total", count),
        "n_items": meta.get("n_items"), "parent_candidate_sha256": meta["manifest_sha256"],
        "score_sha256": scores["sha256"], "manifest_sha256": sha256(args.output),
    }, meta=True)
    print(f"Saved {count} re-ranked candidate lists to {args.output}")


def encode_neighbors(args):
    from mmrr.hars import encode_hars

    encode_hars(args.dataset, args.model, args.revision, args.precision, args.output,
                args.k, args.batch_size, args.device, args.smoke_examples)


def add_hardness(args):
    from mmrr.hars import attach_hars

    attach_hars(args.examples, args.neighbors, args.output)


def train(args):
    from mmrr.train import train_adapter

    if args.max_steps == 0 or args.max_steps < -1 or args.beta <= 0:
        raise ValueError("max-steps must be -1 or positive, and beta positive")
    train_adapter(args)


def score(args):
    from mmrr.score import score_manifest

    print(score_manifest(args))


def _load_manifest(path):
    meta = verified_sidecar(path, "manifest_sha256")
    if meta["split"] not in ("val", "test"):
        raise ValueError("Evaluation requires a natural validation or test manifest")
    rows = list(read_jsonl(path))
    k = meta["k"]
    min_candidates = 0 if meta.get("method") in V2_METHODS else k
    if len(rows) != meta["n_users"] or any(not min_candidates <= len(row["candidates"]) <= k for row in rows):
        raise ValueError("Candidate manifest size differs from its metadata")
    return rows, meta


def evaluate(args):
    from mmrr.data.loaders import read_interactions
    from mmrr.eval.experiment import evaluate_natural

    rows, meta = _load_manifest(args.manifest)
    popularity = None
    if args.popularity:
        popularity = Counter(item for _, ids in read_interactions(meta["dataset"], "train") for item in ids)
    reference = None
    if args.reference_content is not None:
        reference, ref_meta = _load_manifest(args.reference_content)
        if any(meta[key] != ref_meta[key] for key in ("dataset", "split")):
            raise ValueError("Content reference must use the same dataset and split")
    report, per_user = evaluate_natural(rows, read_jsonl(args.scores) if args.scores else None,
                                         k=args.k, n_items=args.catalog_size or meta.get("n_items"),
                                         popularity=popularity, content_reference=reference,
                                         candidate_budget=meta["k"] if meta.get("method") in V2_METHODS else None)
    summary = args.output / "metrics.json"
    ranks = args.output / "ranks.jsonl"
    require_new(summary, ranks)
    save_jsonl(ranks, per_user)
    save_json(summary, {
        **report, "dataset": meta["dataset"], "split": meta["split"],
        "n_users_in_split": meta.get("n_users_total", meta["n_users"]),
        "candidate_sha256": meta["manifest_sha256"],
        "score_sha256": sha256(args.scores) if args.scores else None,
        "ranks_sha256": sha256(ranks),
    }, meta=True)
    print(json.dumps(report, indent=2))


def fuse(args):
    from mmrr.eval.experiment import evaluate_natural, fused_runs

    rows, meta = _load_manifest(args.manifest)
    if args.weight is None and meta["split"] != "val":
        raise ValueError("Select fusion weights on validation; set --weight explicitly on test")
    scores = list(read_jsonl(args.scores))
    options = [args.weight] if args.weight is not None else args.weights
    comparisons = []
    for weight in options:
        ranked = fused_runs(rows, scores, weight)
        metrics, _ = evaluate_natural(rows, ranked)
        comparisons.append({"weight": weight, **metrics["ranking"]})
    selected = max(comparisons, key=lambda row: (row["NDCG@10"], -row["weight"]))["weight"]
    report = args.output.with_suffix(".meta.json")
    require_new(args.output, report)
    save_jsonl(args.output, fused_runs(rows, scores, selected))
    save_json(report, {
        "split": meta["split"], "candidate_sha256": meta["manifest_sha256"],
        "qwen_score_sha256": sha256(args.scores), "selection_metric": "NDCG@10",
        "weight": selected, "comparisons": comparisons, "sha256": sha256(args.output),
    }, meta=True)
    print(json.dumps({"selected": selected, "comparisons": comparisons}, indent=2))


def compare(args):
    from mmrr.eval.experiment import paired_bootstrap, ranking_movement, retrieval_movement

    require_new(args.output)
    metadata = [load_json(path.with_name("metrics.json")) for path in (args.baseline, args.variant)]
    for path, meta in zip((args.baseline, args.variant), metadata, strict=True):
        if meta["ranks_sha256"] != sha256(path):
            raise ValueError(f"Rank data differs from its evaluation metadata: {path}")
    left, right = metadata
    if any(left[field] != right[field] for field in ("dataset", "split", "k")):
        raise ValueError("Paired runs must use the same dataset, split and cutoff")
    if not args.different_candidates and left["candidate_sha256"] != right["candidate_sha256"]:
        raise ValueError("Use the same natural candidates or pass --different-candidates")
    if args.ranking_k is not None and args.ranking_k > left["k"]:
        raise ValueError("Ranking cutoff exceeds the candidate budget")
    before, after = (list(read_jsonl(path)) for path in (args.baseline, args.variant))
    result = paired_bootstrap(before, after, samples=args.samples, seed=args.seed,
                              retrieval_k=left["k"] if args.different_candidates else None,
                              ranking_k=args.ranking_k)
    comparison = {"baseline_sha256": left["ranks_sha256"], "variant_sha256": right["ranks_sha256"],
                  "samples": args.samples, "seed": args.seed, "metrics": result}
    if args.different_candidates:
        baseline_hits = {row["user"] for row in before if row["retrieval_rank"] is not None}
        variant_hits = {row["user"] for row in after if row["retrieval_rank"] is not None}
        comparison["candidate_hits"] = {"baseline": len(baseline_hits), "variant": len(variant_hits),
                                        "gained": len(variant_hits - baseline_hits),
                                        "lost": len(baseline_hits - variant_hits)}
        if args.ranking_k is not None:
            comparison["retrieval_movement"] = retrieval_movement(before, after, args.ranking_k)
    elif args.ranking_k is not None:
        comparison["ranking_movement"] = ranking_movement(before, after, args.ranking_k, depth=left["k"])
    save_json(args.output, comparison, meta=True)
    print(json.dumps(result, indent=2))


def report(args):
    """Aggregate available seeds into a table without inventing pending results."""
    from mmrr.eval.experiment import RANK_METRICS

    spec = load_json(args.matrix)
    rows = []
    common = None
    for variant in spec["variants"]:
        runs = []
        seeds = variant["seeds"]
        for seed in seeds:
            label = variant["name"] if seed is None else f"{variant['name']}_{seed}"
            path = args.results / label / "metrics.json"
            if path.exists():
                metrics = load_json(path)
                if (metrics["n_users"] != metrics["n_users_in_split"] or metrics["dataset"] != spec["dataset"]
                        or metrics["k"] != spec["k"]):
                    raise ValueError(f"{label} must use the full split and the matrix's dataset and cutoff")
                key = tuple(metrics[field] for field in ("candidate_sha256", "split", "n_users", "k"))
                if common is not None and common != key:
                    raise ValueError(f"Evaluation inputs for {label} do not match the other runs")
                common = key
                runs.append(metrics)
        present = len(runs)
        row = {"experiment": variant["name"], "runs_done": present, "runs_planned": len(seeds),
               "candidate_recall": runs[0]["candidate_recall"] if present else None}
        for name in RANK_METRICS:
            values = [r["ranking"][name] for r in runs]
            row[f"{name}_mean"] = statistics.mean(values) if present else None
            row[f"{name}_sd"] = statistics.stdev(values) if present > 1 else None
        rows.append(row)
    require_new(args.output)
    with atomic_path(args.output) as temp, temp.open("w", encoding="utf-8", newline="") as stream:
        writer = csv.DictWriter(stream, fieldnames=list(rows[0]))
        writer.writeheader()
        writer.writerows(rows)
    print(args.output)


def benchmark(args):
    from mmrr.score import benchmark as run

    require_new(args.output)
    if args.warmup < 0:
        raise ValueError("warmup must be non-negative")
    save_json(args.output, run(args), meta=True)
    print(args.output)


def recommend(args):
    from mmrr.data.loaders import load_catalog
    from mmrr.data.schema import Sequence
    from mmrr.eval.ranking import candidate_record
    from mmrr.interest import FaissInterestSearch, retrieve_interest
    from mmrr.prepare import clip_vectors
    from mmrr.score import make_hf_scorer, score_batch, scorer_options, scoring_prompt

    if not 1 <= len(args.history) <= 5 or args.show > args.k:
        raise ValueError("Use one to five chronological item IDs and show <= K")
    ids, vectors = clip_vectors(args.cache)
    if not set(args.history) <= set(ids.tolist()):
        raise ValueError("Unknown history item ID")
    catalog = load_catalog(args.dataset, include_interaction_ids=False)
    seq = Sequence("demo", args.history, -1)
    if args.faiss_depth:
        search = FaissInterestSearch(ids, vectors, args.faiss_depth)
        query, items, scores = search.retrieve(seq, args.k)
    else:
        query, items, scores = next(retrieve_interest([seq], ids, vectors, k=args.k))
    if not args.clip_only:
        scorer_options(args)
        result = next(score_batch([candidate_record(query, items, scores)], catalog,
                                  make_hf_scorer(args), scoring_prompt(args), args.dataset))
        items = result["reranked"]
    print(json.dumps([{"item": item, "title": catalog[item].title} for item in items[:args.show]],
                     ensure_ascii=False, indent=2))


def add_model_arguments(parser, *, scoring=False):
    parser.add_argument("--model", default=DEFAULT_QWEN)
    parser.add_argument("--revision", default=QWEN_REVISION)
    parser.add_argument("--precision", choices=("bf16", "fp16", "fp32"), default="bf16")
    if scoring:
        parser.add_argument("--device", choices=("cuda", "cpu"), default="cuda")
        parser.add_argument("--adapter", type=Path)
        parser.add_argument("--sft-adapter", type=Path)
        parser.add_argument("--batch-size", type=positive, default=1)
        parser.add_argument("--template", choices=TEMPLATES, default="onerec")
        parser.add_argument("--history-images", action="store_true")
        parser.add_argument("--no-candidate-images", action="store_true")


def parser():
    root = argparse.ArgumentParser(description=__doc__)
    root.set_defaults(dataset=DATASET)
    commands = root.add_subparsers(required=True, dest="command")

    def command(name, action, help_text, *, output=False):
        sub = commands.add_parser(name, help=help_text)
        sub.set_defaults(action=action)
        if output:
            sub.add_argument("--output", type=Path, required=True)
        return sub

    def cache_arg(sub):
        sub.add_argument("--cache", type=Path, default=emb_dir(DATASET))

    def manifest_arg(sub):
        sub.add_argument("--manifest", type=Path, required=True)

    def slate_args(sub):
        sub.add_argument("--show", type=positive, default=10)
        sub.add_argument("--near-duplicate-threshold", type=fraction)
        sub.add_argument("--slate-window", type=positive, default=50)

    def v2_serving_args(sub):
        cache_arg(sub)
        slate_args(sub)
        sub.add_argument("--v2-config", type=Path, default=V2_CONFIG)
        sub.add_argument("--retriever", choices=("v2-hybrid", "hybrid-two-tower"), default="hybrid-two-tower")
        sub.add_argument("--two-tower", type=Path, help="Full-data retrieval tower")
        sub.add_argument("--video-embeddings", type=Path, help="Catalog index for the retrieval tower")
        sub.add_argument("--tower-quota", type=int, default=0, help="Reserve this many tower-only slots within K")
        sub.add_argument("--interest-ranker", type=Path)
        sub.add_argument("--towers", type=Path, help="Checkpoint directory for the ranker's separate tower features")
        sub.add_argument("--lightgbm", type=Path, help="Ranking fallback or primary ranker if DIN is omitted")
        sub.add_argument("--k", type=positive, default=400)
        sub.add_argument("--threads", type=positive, default=1)

    sub = command("preflight", preflight, "check data paths and the optional CUDA environment")
    sub.add_argument("--gpu", action="store_true")
    sub = command("candidates", candidates, "generate a natural Top-K manifest", output=True)
    cache_arg(sub)
    sub.add_argument("--split", choices=("train", "val", "test"), required=True)
    sub.add_argument("--k", type=positive, default=100)
    sub.add_argument("--batch-size", type=positive, default=128)
    sub.add_argument("--max-users", type=positive)
    sub.add_argument("--retriever", choices=("clip", "covisit", "transition", "hybrid", *V2_METHODS), default="clip")
    sub.add_argument("--behavior-train-manifest", type=Path,
                     help="Fit behavior retrieval on these training users; defaults to all training users")
    sub.add_argument("--clip-manifest", type=Path, help="Use existing CLIP candidates as the hybrid content route")
    sub.add_argument("--sequence-model", type=Path, help="Add a trained SASRec route to hybrid retrieval")
    sub.add_argument("--benchmark-users", type=positive, default=0,
                     help="Measure CPU live retrieval latency on this many validation queries")
    sub.add_argument("--v2-config", type=Path, help="V2 retrieval configuration (defaults to configs/v2/e1.json)")
    sub.add_argument("--two-tower", type=Path, help="Trained V2 checkpoint directory")
    sub.add_argument("--video-embeddings", type=Path, help="Exported V2 index directory")
    sub.add_argument("--tower-quota", type=int, default=0, help="Reserve this many tower-only slots within K")
    sub.add_argument("--threads", type=positive, default=1, help="PyTorch CPU threads for V2 retrieval")
    sub = command("prepare-prefixes", prepare_prefixes, "export all V2 chronological training prefixes", output=True)
    sub.add_argument("--config", type=Path, default=V2_CONFIG)
    sub = command("fit-two-tower", fit_two_tower, "fit the V2 multimodal next-item retriever", output=True)
    cache_arg(sub)
    sub.add_argument("--config", type=Path, default=V2_CONFIG)
    sub.add_argument("--device", choices=("cpu", "cuda"), default="cpu")
    sub.add_argument("--threads", type=positive, default=4)
    sub.add_argument("--holdout-fold", type=positive, help="Exclude this user fold when fitting ranking features")
    sub = command("export-video-embeddings", export_video_embeddings, "export catalog-aligned V2 vectors", output=True)
    cache_arg(sub)
    sub.add_argument("--two-tower", type=Path, required=True)
    sub.add_argument("--batch-size", type=positive, default=512)
    sub.add_argument("--threads", type=positive, default=4)
    sub = command("prepare", prepare, "build matched random/retrieved train examples", output=True)
    cache_arg(sub)
    manifest_arg(sub)
    sub.add_argument("--seed", type=int, default=2025)
    sub.add_argument("--negatives", type=positive, default=4)
    sub.add_argument("--rank-low", type=positive, default=1)
    sub.add_argument("--rank-high", type=positive, default=50)
    sub = command("fit-ranker", fit_ranker, "fit LightGBM using cross-fitted behavior candidates", output=True)
    cache_arg(sub)
    sub.add_argument("--clip-manifest", type=Path, required=True, help="Natural CLIP training candidates")
    sub.add_argument("--training-k", type=positive, help="Train on this prefix of the CLIP routes")
    sub.add_argument("--folds", type=positive, default=5)
    sub.add_argument("--seed", type=int, default=2025)
    sub.add_argument("--rounds", type=positive, default=120)
    sub.add_argument("--threads", type=positive, default=4)
    sub = command("prepare-interest-training", prepare_interest_training,
                  "build user-folded natural candidate groups for V2 ranking", output=True)
    cache_arg(sub)
    sub.add_argument("--clip-manifest", type=Path, required=True)
    sub.add_argument("--config", type=Path, default=E2_CONFIG)
    sub.add_argument("--retrieval-towers", type=Path, help="Use fold-excluded towers to generate four-route training groups")
    sub.add_argument("--tower-quota", type=int, default=0, help="Use the same tower-only quota during training")
    sub = command("fit-interest-ranker", fit_interest_ranker, "train the V2 candidate-aware ranker", output=True)
    cache_arg(sub)
    sub.add_argument("--training", type=Path, required=True, help="Output directory from prepare-interest-training")
    sub.add_argument("--config", type=Path, default=E2_CONFIG)
    sub.add_argument("--objective", choices=("listwise", "pairwise"), default="listwise")
    sub.add_argument("--towers", type=Path, help="Optional out-of-fold and full-training tower directory")
    sub.add_argument("--semantic-cache", type=Path, help="Optional offline Qwen cover feature cache")
    sub.add_argument("--cover-channels", choices=("both", "semantic", "ocr", "none"), default="both",
                     help="Ablate cover channels while keeping the same ranking feature columns")
    sub.add_argument("--threads", type=positive, default=4)
    sub = command("build-cover-features", build_cover_features, "build ranking vectors from a Qwen archive", output=True)
    cache_arg(sub)
    sub.add_argument("--archive", type=Path, required=True)
    sub.add_argument("--width", type=positive, default=64)
    sub.add_argument("--seed", type=int, default=2025)
    sub = command("fit-sequence", fit_sequence, "train a causal SASRec retriever on training users", output=True)
    cache_arg(sub)
    sub.add_argument("--epochs", type=positive, default=3)
    sub.add_argument("--device", choices=("cpu", "cuda"), default="cpu")
    sub.add_argument("--seed", type=int, default=2025)
    sub.add_argument("--threads", type=positive, default=4)
    sub.add_argument("--batch-size", type=positive, default=256)
    sub = command("prepare-shortlist-training", prepare_shortlist_training,
                  "export Qwen pairs from nested cross-fitted LightGBM shortlists", output=True)
    cache_arg(sub)
    sub.add_argument("--clip-manifest", type=Path, required=True)
    sub.add_argument("--k", type=positive, default=20)
    sub.add_argument("--folds", type=positive, default=5)
    sub.add_argument("--inner-folds", type=positive, default=3)
    sub.add_argument("--seed", type=int, default=2025)
    sub.add_argument("--rounds", type=positive, default=120)
    sub.add_argument("--threads", type=positive, default=4)
    sub = command("rank", rank, "rerank a natural candidate manifest with a saved model", output=True)
    cache_arg(sub)
    manifest_arg(sub)
    sub.add_argument("--ranker", type=Path, required=True)
    sub.add_argument("--ranker-type", choices=("lightgbm", "interest"), default="lightgbm")
    sub.add_argument("--towers", type=Path, help="Optional tower directory used by the interest ranker")
    sub.add_argument("--batch-size", type=positive, default=16, help="Interest scoring batch size")
    sub.add_argument("--threads", type=positive, default=1, help="CPU threads for interest scoring")
    sub.add_argument("--benchmark-users", type=positive, default=200)
    sub.add_argument("--allow-larger-budget", action="store_true",
                     help="Evaluate a frozen ranker on a candidate budget above its training budget")
    sub = command("benchmark-hybrid", benchmark_hybrid, "time live hybrid retrieval and LightGBM", output=True)
    cache_arg(sub)
    sub.add_argument("--ranker", type=Path, required=True)
    sub.add_argument("--sequence-model", type=Path)
    sub.add_argument("--k", type=positive, required=True)
    sub.add_argument("--users", type=positive, default=200)
    sub.add_argument("--warmup", type=int, default=10)
    sub.add_argument("--seed", type=int, default=2025)
    sub = command("recommend-v2", recommend_v2, "serve a single V2 recommendation with fallbacks")
    v2_serving_args(sub)
    sub.add_argument("--request-id", default="demo")
    sub.add_argument("--history", type=int, nargs="*", default=[], help="Original video IDs, oldest first")
    sub = command("benchmark-v2", benchmark_v2, "time V2 live retrieval, ranking and slate assembly", output=True)
    v2_serving_args(sub)
    sub.add_argument("--users", type=positive, default=200)
    sub.add_argument("--warmup", type=int, default=15)
    sub.add_argument("--seed", type=int, default=2025)
    sub = command("rerank-slate", rerank_slate, "apply optional list rules to fixed ranking scores", output=True)
    cache_arg(sub)
    manifest_arg(sub)
    slate_args(sub)
    sub.add_argument("--scores", type=Path, required=True)
    sub = command("shortlist", shortlist, "export the top re-ranked items for the next stage", output=True)
    manifest_arg(sub)
    sub.add_argument("--scores", type=Path, required=True)
    sub.add_argument("--k", type=positive, required=True)
    sub = command("hars-neighbors", encode_neighbors, "encode the Qwen catalog and prepare neighbor distributions", output=True)
    add_model_arguments(sub)
    sub.add_argument("--device", choices=("cuda", "cpu"), default="cuda")
    sub.add_argument("--k", type=positive, default=10)
    sub.add_argument("--batch-size", type=positive, default=4)
    sub.add_argument("--smoke-examples", type=Path, help="Encode a small catalog supporting this smoke fixture")
    sub = command("hars-attach", add_hardness, "attach offline HaRS weights to preferences", output=True)
    sub.add_argument("--examples", type=Path, required=True)
    sub.add_argument("--neighbors", type=Path, required=True)
    sub = command("train", train, "train or resume a single-GPU LoRA adapter", output=True)
    add_model_arguments(sub)
    sub.add_argument("--stage", choices=("sft", "dpo", "hanorec", "shortlist-sft", "pairwise"), required=True)
    sub.add_argument("--examples", type=Path, required=True)
    sub.add_argument("--sft-adapter", type=Path)
    sub.add_argument("--resume", action="store_true")
    sub.add_argument("--seed", type=int, default=2025)
    sub.add_argument("--batch-size", type=positive, default=2)
    sub.add_argument("--accumulation", type=positive, default=8)
    sub.add_argument("--epochs", type=positive_float, default=1)
    sub.add_argument("--max-steps", type=int, default=-1)
    sub.add_argument("--save-steps", type=positive, default=100)
    sub.add_argument("--lr", type=positive_float, default=1e-4)
    sub.add_argument("--rank", type=positive, default=8)
    sub.add_argument("--lora-alpha", type=positive, default=32)
    sub.add_argument("--lora-dropout", type=fraction, default=0.05)
    sub.add_argument("--beta", type=positive_float, default=0.1)
    sub.add_argument("--sigma", type=nonnegative_float, default=0.05)
    sub.add_argument("--max-tokens", type=positive, default=4096)
    sub = command("score", score, "score a manifest in resumable shards using HF", output=True)
    manifest_arg(sub)
    add_model_arguments(sub, scoring=True)
    sub.add_argument("--hits-only", action="store_true")
    sub.add_argument("--max-users", type=positive)
    sub.add_argument("--shard-users", type=positive, default=16)
    sub = command("evaluate", evaluate, "compute conditional and all-user ranking metrics", output=True)
    manifest_arg(sub)
    sub.add_argument("--scores", type=Path)
    sub.add_argument("--k", type=positive)
    sub.add_argument("--catalog-size", type=positive)
    sub.add_argument("--popularity", action="store_true")
    sub.add_argument("--reference-content", type=Path, help="Natural CLIP manifest for target-source slices")
    sub = command("fuse", fuse, "combine fixed upstream ranks with Qwen ranks", output=True)
    manifest_arg(sub)
    sub.add_argument("--scores", type=Path, required=True)
    weights = sub.add_mutually_exclusive_group()
    weights.add_argument("--weight", type=fraction)
    weights.add_argument("--weights", nargs="+", type=fraction, default=[0, 0.25, 0.5, 0.75, 1])
    sub = command("compare", compare, "paired user bootstrap for two evaluated rankings", output=True)
    sub.add_argument("--baseline", type=Path, required=True)
    sub.add_argument("--variant", type=Path, required=True)
    sub.add_argument("--samples", type=positive, default=2000)
    sub.add_argument("--seed", type=int, default=2025)
    sub.add_argument("--different-candidates", action="store_true",
                     help="Compare natural candidate sets by user and include the recall difference")
    sub.add_argument("--ranking-k", type=positive, help="Include HR at this cutoff and same-candidate hit movement")
    sub = command("report", report, "summarize completed experiment runs and seeds", output=True)
    sub.add_argument("--matrix", type=Path, required=True)
    sub.add_argument("--results", type=Path, required=True)
    sub = command("benchmark", benchmark, "measure warmed-up retrieval and reranking latency", output=True)
    cache_arg(sub)
    add_model_arguments(sub, scoring=True)
    sub.add_argument("--split", choices=("val", "test"), default="val")
    sub.add_argument("--k", type=positive, default=100)
    sub.add_argument("--warmup", type=int, default=5)
    sub.add_argument("--faiss-depth", type=positive, help="Optional shortlist depth per history item")
    sub.add_argument("--users", type=positive, default=30)
    sub.add_argument("--seed", type=int, default=2025)
    sub = command("recommend", recommend, "demo: retrieve and optionally rerank an item history")
    cache_arg(sub)
    add_model_arguments(sub, scoring=True)
    sub.add_argument("--history", type=positive, nargs="+", required=True)
    sub.add_argument("--k", type=positive, default=100)
    sub.add_argument("--show", type=positive, default=10)
    sub.add_argument("--faiss-depth", type=positive, help="Optional shortlist depth per history item")
    sub.add_argument("--clip-only", action="store_true")
    return root


if __name__ == "__main__":
    if len(sys.argv) > 1 and sys.argv[1].startswith("v3-"):
        from mmrr.v3.cli import main as v3_main
        sys.exit(v3_main(sys.argv[1:]))
    args = parser().parse_args()
    if hasattr(args, "output"):
        with output_lock(args.output):
            args.action(args)
    else:
        args.action(args)
