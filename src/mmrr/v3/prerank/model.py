"""Pre-ranker (design doc 7.3): user-model dot product plus a small MLP.

score(u, i) = a * <short_u, e_i> + MLP([short_u * e_i, log(1 + rank_r), recalled_r for each route r,
log(1 + train_freq_i)]), MLP = 2 hidden layers of width 64. ``e_i`` is the user model's output-side item
embedding; ``a`` is learnt (initialised from the user model's temperature when known).
"""
from __future__ import annotations

import numpy as np
import torch
from torch import nn


def feature_dim(d: int, n_routes: int) -> int:
    return d + 2 * n_routes + 1


class PreRanker(nn.Module):
    def __init__(self, dim: int, n_routes: int, hidden: int = 64, layers: int = 2, dot_scale: float = 10.0):
        super().__init__()
        self.dim, self.n_routes = dim, n_routes
        blocks, width = [], feature_dim(dim, n_routes)
        for _ in range(layers):
            blocks += [nn.Linear(width, hidden), nn.ReLU()]
            width = hidden
        blocks.append(nn.Linear(width, 1))
        self.mlp = nn.Sequential(*blocks)
        self.log_scale = nn.Parameter(torch.tensor(float(np.log(dot_scale))))

    def forward(self, short: torch.Tensor, items: torch.Tensor, ranks: torch.Tensor, log_freq: torch.Tensor,
                mask: torch.Tensor | None = None) -> torch.Tensor:
        """short (B, d), items (B, P, d), ranks (B, R, P) 1-based (0 = not recalled), log_freq (B, P) -> (B, P)."""
        prod = short[:, None, :] * items
        dot = prod.sum(-1)
        recalled = (ranks > 0).float()
        log_rank = torch.log1p(ranks.float()) * recalled
        feats = torch.cat([prod, log_rank.transpose(1, 2), recalled.transpose(1, 2), log_freq[..., None]], dim=-1)
        out = self.log_scale.exp() * dot + self.mlp(feats).squeeze(-1)
        if mask is not None:
            out = out.masked_fill(~mask, float("-inf"))
        return out


def listwise_loss(logits: torch.Tensor, target_index: torch.Tensor | None = None,
                  teacher: torch.Tensor | None = None, ce_weight: float = 1.0, kl_weight: float = 1.0,
                  temperature: float = 1.0) -> torch.Tensor:
    """Target softmax CE over the pool, plus listwise KL(teacher || student) when teacher logits are given."""
    log_p = torch.log_softmax(logits, dim=-1)
    loss = logits.new_zeros(())
    if target_index is not None and ce_weight:
        loss = loss + ce_weight * -log_p.gather(1, target_index[:, None]).mean()
    if teacher is not None and kl_weight:
        finite = torch.isfinite(logits)
        t = torch.log_softmax((teacher / temperature).masked_fill(~finite, float("-inf")), dim=-1)
        kl = (t.exp() * (t - log_p)).masked_fill(~finite, 0.0).sum(-1).mean()
        loss = loss + kl_weight * kl
    return loss
