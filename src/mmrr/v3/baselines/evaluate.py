"""Full-catalog evaluation shared by every baseline.

Ranking rule (written into every metrics file):
- every catalog item is scored; the user's history items are excluded (score -inf), as in the
  V2 retrieval code (``retrieval_v2.merge_routes`` and ``sequence.SequenceSearch`` both drop
  history items). On protocol A the target never appears in the history (0 of 5,000 validation
  users), so exclusion only removes impossible candidates. ``rank_with_history`` keeps the
  no-exclusion rank for reference;
- rank = 1 + #items scored strictly higher + floor(#other items with an equal score / 2), i.e. the
  expected rank under random tie-breaking, so tied popularity or kNN scores are not flattered;
- Recall@K uses the same full-catalog rank (one model = one retrieval route).
"""
from __future__ import annotations

from typing import Callable

import numpy as np
import torch

from mmrr.v3.baselines.data import Holdout
from mmrr.v3.eval import metrics

RANK_RULE = ("full catalog, history items excluded, rank = 1 + higher + floor(ties / 2); "
             "Recall@K from the same rank")


def ranks_from_scores(scores: torch.Tensor, histories: list[np.ndarray], targets: np.ndarray,
                      exclude_history: bool = True) -> np.ndarray:
    """scores: (B, N + 1) over rows (column 0 = padding). Returns 1-based ranks, 0 if target unknown."""
    scores = scores.float().clone()
    scores[:, 0] = -torch.inf
    if exclude_history:
        for b, history in enumerate(histories):
            if len(history):
                scores[b, torch.as_tensor(history)] = -torch.inf
    target = torch.as_tensor(targets, dtype=torch.long)
    own = scores.gather(1, target[:, None])
    higher = (scores > own).sum(1)
    ties = (scores == own).sum(1) - 1
    ranks = (1 + higher + ties // 2).numpy().astype(np.int64)
    ranks[np.asarray(targets) == 0] = 0  # unknown target: never retrieved
    return ranks


ScoreFn = Callable[[list[np.ndarray]], torch.Tensor]


def rank_holdout(score_fn: ScoreFn, data: Holdout, batch_size: int = 1000) -> tuple[np.ndarray, np.ndarray]:
    """Run ``score_fn`` over the holdout in batches; returns (ranks, ranks_with_history)."""
    ranks, with_history = [], []
    for start in range(0, len(data), batch_size):
        histories = data.histories[start:start + batch_size]
        targets = data.targets[start:start + batch_size]
        scores = score_fn(histories)
        ranks.append(ranks_from_scores(scores, histories, targets, True))
        with_history.append(ranks_from_scores(scores, histories, targets, False))
    return np.concatenate(ranks), np.concatenate(with_history)


def as_optional(ranks: np.ndarray) -> list[int | None]:
    return [None if int(r) <= 0 else int(r) for r in ranks]


def summarize(ranks: np.ndarray, with_history: np.ndarray | None = None) -> dict:
    values = as_optional(ranks)
    out = metrics.summarize(values, retrieval_ranks=values)
    if with_history is not None:
        alt = as_optional(with_history)
        out["noexcl_HR@10"] = metrics.hr(alt, 10)
        out["noexcl_NDCG@10"] = metrics.ndcg(alt, 10)
        out["noexcl_Recall@400"] = metrics.hr(alt, 400)
    return out


def ndcg10(ranks: np.ndarray) -> float:
    return metrics.ndcg(as_optional(ranks), 10)


def rank_rows(data: Holdout, ranks: np.ndarray, with_history: np.ndarray):
    for qid, target, rank, alt in zip(data.query_ids, data.target_ids, ranks, with_history, strict=True):
        yield {"query_id": qid, "target": int(target), "rank": None if rank <= 0 else int(rank),
               "rank_with_history": None if alt <= 0 else int(alt)}
