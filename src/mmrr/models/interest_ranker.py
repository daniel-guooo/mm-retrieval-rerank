"""DIN-style candidate-conditioned attention over viewing history."""
from __future__ import annotations

import torch
import torch.nn.functional as F
from torch import nn


class InterestRanker(nn.Module):
    def __init__(self, item_features, mean, std, *, width, hidden, history_length, dropout):
        super().__init__()
        self.register_buffer("item_features", item_features, persistent=False)
        self.register_buffer("mean", mean, persistent=False)
        self.register_buffer("std", std, persistent=False)
        self.register_buffer("positions", torch.linspace(-1, 0, history_length), persistent=False)
        self.project = nn.Linear(item_features.shape[1], width, bias=False)
        self.attention = nn.Sequential(nn.Linear(2 * width + 2, hidden), nn.SiLU(), nn.Linear(hidden, 1))
        self.score = nn.Sequential(nn.Linear(3 * width + 2 * len(mean), hidden), nn.LayerNorm(hidden),
                                   nn.SiLU(), nn.Dropout(dropout), nn.Linear(hidden, 1))

    def forward(self, history, candidates, features):
        mask = history >= 0
        viewed = F.normalize(self.project(self.item_features[history.clamp_min(0)]), dim=-1)
        videos = F.normalize(self.project(self.item_features[candidates]), dim=-1)
        product = videos[:, :, None, :] * viewed[:, None, :, :]
        difference = videos[:, :, None, :] - viewed[:, None, :, :]
        cosine = product.sum(dim=-1, keepdim=True)
        position = self.positions[-history.shape[1]:].expand(*cosine.shape[:-1]).unsqueeze(-1)
        attention = self.attention(torch.cat((product, difference, cosine, position), dim=-1)).squeeze(-1)
        # A finite mask permits empty histories to produce an exact zero context.
        weights = attention.masked_fill(~mask[:, None, :], torch.finfo(attention.dtype).min).softmax(dim=-1)
        context = (weights * mask[:, None, :]) @ viewed
        present = torch.isfinite(features)
        normalized = torch.where(present, ((features - self.mean) / self.std).clamp(-10, 10), 0.0)
        combined = torch.cat((videos, context, videos * context, normalized, ~present), dim=-1)
        return self.score(combined).squeeze(-1)


def ranking_loss(scores, targets, objective):
    if objective == "listwise":
        return F.cross_entropy(scores, targets)
    if objective != "pairwise":
        raise ValueError(f"Unknown ranking objective: {objective}")
    losses = F.softplus(scores - scores.gather(1, targets[:, None]))
    negatives = torch.ones_like(losses, dtype=torch.bool).scatter_(1, targets[:, None], False)
    return losses[negatives].mean()
