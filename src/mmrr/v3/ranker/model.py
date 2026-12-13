"""Target-attention + RankMixer-lite ranker (design doc 8.1). CPU inference, no CUDA dependency.

Per candidate the model builds T = 8 tokens of width d:
  0 candidate embedding        (ID embedding + projected aligned content vector)
  1 target attention output    (candidate attends over the history, 4 heads, relative position bias)
  2 user short vector          (masked mean + newest history embedding)
  3 best-matching interest     (the history embedding most similar to the candidate)
  4.. one token per dense feature group (route, user-model signals, popularity, content match)
Two RankMixer blocks (parameter-free token mixing + per-token FFN) are pooled into an MLP head.
The control (arch="concat") flattens the same tokens into an MLP.
"""
from __future__ import annotations

import math

import torch
import torch.nn.functional as F
from torch import nn

from mmrr.v3.ranker.settings import V2


class RankMixerBlock(nn.Module):
    def __init__(self, tokens: int, width: int, mult: int, dropout: float):
        super().__init__()
        if width % tokens:
            raise ValueError("width must be divisible by the number of tokens")
        self.tokens = tokens
        hidden = width * mult
        self.norm1 = nn.LayerNorm(width)
        self.norm2 = nn.LayerNorm(width)
        self.w1 = nn.Parameter(torch.empty(tokens, width, hidden))
        self.b1 = nn.Parameter(torch.zeros(tokens, hidden))
        self.w2 = nn.Parameter(torch.empty(tokens, hidden, width))
        self.b2 = nn.Parameter(torch.zeros(tokens, width))
        for w in (self.w1, self.w2):
            nn.init.kaiming_uniform_(w.view(-1, w.shape[-1]), a=math.sqrt(5))
        self.dropout = nn.Dropout(dropout) if dropout > 0 else nn.Identity()

    def mix(self, x):
        # split every token into T heads and regroup head h of all tokens into new token h
        *lead, t, d = x.shape
        return x.reshape(*lead, t, t, d // t).transpose(-3, -2).reshape(*lead, t, d)

    def forward(self, x):
        x = self.norm1(x + self.mix(x))
        y = torch.einsum("...td,tdh->...th", x, self.w1) + self.b1
        y = torch.einsum("...th,thd->...td", self.dropout(F.gelu(y)), self.w2) + self.b2
        return self.norm2(x + self.dropout(y))


class RankerNet(nn.Module):
    def __init__(self, *, n_rows: int, content: torch.Tensor | None, mean: torch.Tensor, std: torch.Tensor,
                 arch: str, width: int, heads: int, blocks: int, ffn_mult: int, dropout: float, item_id: str,
                 id_dim: int, content_input: bool, target_attention: bool, history_cap: int,
                 drop_groups=(), id_init: torch.Tensor | None = None, id_dropout: float = 0.0,
                 groups: dict | None = None, features=None, **_):
        super().__init__()
        self.arch, self.width, self.heads, self.id_dropout = arch, width, heads, id_dropout
        self.target_attention, self.history_cap = target_attention, history_cap
        if item_id == "none" and not content_input:
            raise ValueError("the item encoder needs an ID embedding, content input or both")
        self.id_emb = None
        if item_id != "none":
            if id_init is not None:
                id_dim = id_init.shape[1]
            self.id_emb = nn.Embedding(n_rows, id_dim, padding_idx=0)
            nn.init.normal_(self.id_emb.weight, std=0.02)
            if id_init is not None:
                with torch.no_grad():
                    self.id_emb.weight.copy_(id_init)
            self.id_proj = nn.Linear(id_dim, width, bias=False) if id_dim != width else nn.Identity()
        # content tables: (n_tables, n_rows, dc); table index = fold (0..4) for training, last = full
        if content_input:
            if content is None:
                raise ValueError("content_input needs the aligned content tables")
            self.register_buffer("content", content.float(), persistent=True)
            self.content_proj = nn.Linear(content.shape[-1], width)
        else:
            self.content = None
        self.item_norm = nn.LayerNorm(width)
        self.q, self.k, self.v, self.o = (nn.Linear(width, width) for _ in range(4))
        self.rel_bias = nn.Parameter(torch.zeros(heads, history_cap))
        self.short = nn.Linear(2 * width, width)
        self.interest = nn.Linear(width, width)
        self.register_buffer("mean", mean.float())
        self.register_buffer("std", std.float().clamp_min(1e-6))
        groups = groups or V2.groups
        index = {name: i for i, name in enumerate(features or V2.features)}
        if len(index) != len(mean):
            raise ValueError("feature list and standardisation statistics differ in length")
        keep = torch.ones(len(mean))
        for name in drop_groups:
            keep[[index[f] for f in groups[name]]] = 0
        self.register_buffer("keep", keep)
        self.group_names = list(groups)
        for name, cols in groups.items():
            self.register_buffer(f"cols_{name}", torch.tensor([index[c] for c in cols]), persistent=False)
        self.group_proj = nn.ModuleList(nn.Linear(len(groups[name]), width) for name in self.group_names)
        self.n_tokens = 4 + len(self.group_names)
        if arch == "rankmixer":
            # dropout only in the head: inside the blocks it costs ~30% of CPU training time
            self.blocks = nn.ModuleList(RankMixerBlock(self.n_tokens, width, ffn_mult, 0.0)
                                        for _ in range(blocks))
            self.head = nn.Sequential(nn.Linear(width, width), nn.SiLU(), nn.Dropout(dropout), nn.Linear(width, 1))
        elif arch == "concat":
            self.blocks = nn.ModuleList()
            self.head = nn.Sequential(nn.Linear(self.n_tokens * width, 256), nn.LayerNorm(256), nn.SiLU(),
                                      nn.Dropout(dropout), nn.Linear(256, 64), nn.SiLU(), nn.Linear(64, 1))
        else:
            raise ValueError(f"unknown arch {arch!r}")

    def encode_items(self, rows: torch.Tensor, table: torch.Tensor) -> torch.Tensor:
        out = 0
        if self.id_emb is not None:
            ids = self.id_emb(rows)
            if self.training and self.id_dropout > 0:  # randomly drop the ID branch per item occurrence
                ids = ids * (torch.rand(rows.shape, device=rows.device) >= self.id_dropout).unsqueeze(-1)
            out = self.id_proj(ids)
        if self.content is not None:
            n_rows = self.content.shape[1]
            flat = self.content.reshape(-1, self.content.shape[-1])
            out = out + self.content_proj(flat[table.view(-1, *[1] * (rows.dim() - 1)) * n_rows + rows])
        return self.item_norm(out)

    def forward(self, history: torch.Tensor, candidates: torch.Tensor, features: torch.Tensor,
                table: torch.Tensor) -> torch.Tensor:
        """history (B, L) right-aligned rows (0 = PAD); candidates (B, C) rows; features (B, C, F);
        table (B,) content-table index. Returns logits (B, C)."""
        history = history[:, -self.history_cap:]
        filled = (history > 0).any(dim=0).nonzero()
        history = history[:, int(filled[0]) if len(filled) else history.shape[1] - 1:]
        mask = history > 0
        B, L = history.shape
        C = candidates.shape[1]
        h = self.encode_items(history, table)
        c = self.encode_items(candidates, table)
        tokens = [c]
        if self.target_attention:
            dh = self.width // self.heads
            q = self.q(c).view(B, C, self.heads, dh).transpose(1, 2)
            k = self.k(h).view(B, L, self.heads, dh).transpose(1, 2)
            v = self.v(h).view(B, L, self.heads, dh).transpose(1, 2)
            age = (L - 1 - torch.arange(L, device=history.device)).clamp(max=self.history_cap - 1)
            att = q @ k.transpose(-1, -2) / math.sqrt(dh) + self.rel_bias[:, age][None, :, None, :]
            att = att.masked_fill(~mask[:, None, None, :], float("-inf")).softmax(dim=-1)
            att = torch.nan_to_num(att)  # a row without history attends to nothing
            tokens.append(self.o((att @ v).transpose(1, 2).reshape(B, C, self.width)))
        else:
            tokens.append(torch.zeros_like(c))
        m = mask.unsqueeze(-1).float()
        mean = (h * m).sum(1) / m.sum(1).clamp_min(1)
        tokens.append(self.short(torch.cat([mean, h[:, -1]], dim=-1)).unsqueeze(1).expand(B, C, self.width))
        sim = (c @ h.transpose(1, 2)).masked_fill(~mask[:, None, :], float("-inf"))
        best = sim.argmax(dim=-1)
        tokens.append(self.interest(torch.gather(h, 1, best.unsqueeze(-1).expand(B, C, self.width))))
        x = ((features - self.mean) / self.std).clamp(-10, 10) * self.keep
        for name, proj in zip(self.group_names, self.group_proj):
            tokens.append(proj(x[..., getattr(self, f"cols_{name}")]))
        x = torch.stack(tokens, dim=2)  # (B, C, T, d)
        if self.arch == "rankmixer":
            for block in self.blocks:
                x = block(x)
            return self.head(x.mean(dim=2)).squeeze(-1)
        return self.head(x.flatten(2)).squeeze(-1)


def group_loss(logits: torch.Tensor, target: torch.Tensor, negatives: torch.Tensor, alpha: float,
               log_q: torch.Tensor | None = None) -> torch.Tensor:
    """Group softmax CE with hardness-weighted negatives (design doc 8.3).

    loss = -s_pos + log(exp(s_pos) + sum_j w_j exp(s_j) / q_j),  w_j = 1 + alpha * sigmoid(s_j - s_pos)
    ``negatives`` (B, C) marks usable negatives (padding and protected false negatives excluded).
    ``log_q`` (B, C) is the log inclusion probability of each sampled negative (0 = always kept), so the
    sampled group estimates the softmax over the whole pool. The weights carry no gradient.
    """
    pos = logits.gather(1, target[:, None])
    z = logits if log_q is None else logits - log_q
    if alpha > 0:
        z = z + torch.log1p(alpha * torch.sigmoid(logits - pos)).detach()
    z = z.masked_fill(~negatives, float("-inf")).scatter(1, target[:, None], pos)
    return (torch.logsumexp(z, dim=1) - pos.squeeze(1)).mean()
