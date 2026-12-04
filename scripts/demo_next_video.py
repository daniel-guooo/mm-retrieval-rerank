"""Show live next-video recommendations for a sample of MicroLens test users."""
from __future__ import annotations

import argparse
import random
from pathlib import Path

from pipeline import DATASET, add_model_arguments, positive

from mmrr.data.loaders import load_catalog, load_sequences
from mmrr.data.schema import Sequence
from mmrr.eval.ranking import candidate_record, rank_of
from mmrr.interest import retrieve_interest
from mmrr.paths import emb_dir
from mmrr.prepare import clip_vectors
from mmrr.score import make_hf_scorer, score_batch, scorer_options, scoring_prompt


def sample_test_users(catalog, lookup, count, seed):
    eligible = [
        seq for seq in load_sequences(DATASET, "test")
        if len(seq.history) == 5
        and all(item in lookup for item in seq.history)
        and all(item in catalog and catalog[item].title != f"[unknown {item}]"
                for item in [*seq.history, seq.target])
    ]
    if count > len(eligible):
        raise ValueError(
            f"Requested {count} users, but only {len(eligible)} have five usable history titles and a target title."
        )
    return random.Random(seed).sample(eligible, count)


def run_demo(args):
    print(f"MicroLens next-video demo | Test split | Seed {args.seed}", flush=True)
    print("Loading test histories and the CLIP catalog...", flush=True)
    ids, vectors = clip_vectors(args.cache)
    lookup = {int(item): row for row, item in enumerate(ids)}
    catalog = load_catalog(DATASET, include_interaction_ids=False)
    users = sample_test_users(catalog, lookup, args.users, args.seed)
    if args.k > len(ids) - max(len(set(seq.history)) for seq in users):
        raise ValueError("--k exceeds the number of candidates available after excluding the watch history.")

    scorer_options(args)
    prompt = scoring_prompt(args)
    print("Loading the Qwen reranker...", flush=True)
    scorer = make_hf_scorer(args)

    for index, seq in enumerate(users, 1):
        print(f"\nExample {index} of {len(users)}")
        print("The user recently watched these five videos (oldest to newest):")
        for position, item in enumerate(seq.history, 1):
            print(f"  {position}. {catalog[item].title}")

        print(f"\nPredicting the next video... CLIP is retrieving {args.k} candidates.", flush=True)
        query = Sequence(seq.user, seq.history, -1)
        _, candidates, scores = next(retrieve_interest([query], ids, vectors, k=args.k, lookup=lookup))
        record = candidate_record(query, candidates, scores)
        print(f"Qwen is reranking the {len(candidates)} candidates...", flush=True)
        ranked = next(score_batch([record], catalog, scorer, prompt, DATASET))["reranked"]

        print(f"\nThe user might watch one of these {args.show} videos next:")
        for position, item in enumerate(ranked[:args.show], 1):
            print(f"  {position}. {catalog[item].title}")

        print(f"\nWhat the user actually watched next: {catalog[seq.target].title}")
        clip_rank = rank_of(candidates, seq.target)
        if clip_rank is None:
            print(f"CLIP did not retrieve this video in its top {args.k}.")
        else:
            rerank_rank = rank_of(ranked, seq.target)
            print(f"Actual video's rank: {clip_rank} after CLIP, {rerank_rank} after Qwen.")
        print(f"Top-{args.show} match: {'yes' if seq.target in ranked[:args.show] else 'no'}", flush=True)


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    add_model_arguments(parser, scoring=True)
    parser.add_argument("--cache", type=Path, default=emb_dir(DATASET), help="MicroLens CLIP embedding directory")
    parser.add_argument("--users", type=positive, default=1, help="Number of test users to sample")
    parser.add_argument("--seed", type=int, default=2025, help="Random seed for selecting test users")
    parser.add_argument("--k", type=positive, default=100, help="Number of candidates to rerank")
    parser.add_argument("--show", type=int, choices=(3, 5), default=5, help="Number of predictions to display")
    args = parser.parse_args()
    if args.show > args.k:
        parser.error("--show must be at most --k")
    try:
        run_demo(args)
    except (FileNotFoundError, ValueError) as exc:
        parser.exit(1, f"Demo could not run: {exc}\n")


if __name__ == "__main__":
    main()
