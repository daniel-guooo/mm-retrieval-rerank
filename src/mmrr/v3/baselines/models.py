"""Sequence encoders for the neural baselines: GRU4Rec, SASRec, BERT4Rec and a small HSTU.

All encoders share one item table ``items`` of shape (N + 2, d): row 0 is padding, rows 1..N
are catalog items and row N + 1 is BERT4Rec's [MASK] token. Scores are dot products with the
same table (tied input/output embeddings), so ``item_embeddings()`` is the full-catalog
item tower that downstream retrieval can use directly.

Inputs are right-padded (B, T) row tensors. Causal models read the user state at the last
real position; BERT4Rec appends [MASK] after the history and reads it there.
"""
from __future__ import annotations

import math

import torch
import torch.nn.functional as F
from torch import nn


class SeqEncoder(nn.Module):
    causal = True

    def __init__(self, n_items: int, dim: int, max_len: int, dropout: float):
        super().__init__()
        self.n_items, self.dim, self.max_len = n_items, dim, max_len
        self.items = nn.Embedding(n_items + 2, dim, padding_idx=0)
        self.bias = nn.Parameter(torch.zeros(n_items + 1))
        self.dropout = nn.Dropout(dropout)
        nn.init.normal_(self.items.weight, std=dim ** -0.5)
        with torch.no_grad():
            self.items.weight[0].zero_()

    @property
    def mask_token(self) -> int:
        return self.n_items + 1

    def forward(self, tokens: torch.Tensor) -> torch.Tensor:  # (B, T) -> (B, T, d)
        raise NotImplementedError

    def output_table(self) -> torch.Tensor:  # (N + 1, d), row 0 = padding
        return self.items.weight[: self.n_items + 1]

    def logits(self, hidden: torch.Tensor) -> torch.Tensor:  # (P, d) -> (P, N + 1)
        return hidden @ self.output_table().T + self.bias

    def item_embeddings(self) -> torch.Tensor:  # (N, d), catalog order
        return self.items.weight[1: self.n_items + 1]

    def state(self, histories: list[torch.Tensor]) -> torch.Tensor:
        """User vectors (B, d) from histories of rows (oldest first, already cut to max_len)."""
        extra = 0 if self.causal else 1
        width = max(len(h) for h in histories) + extra
        tokens = torch.zeros(len(histories), width, dtype=torch.long)
        lengths = torch.zeros(len(histories), dtype=torch.long)
        for b, h in enumerate(histories):
            tokens[b, : len(h)] = h
            if not self.causal:
                tokens[b, len(h)] = self.mask_token
            lengths[b] = len(h)
        hidden = self(tokens)
        index = lengths - 1 if self.causal else lengths
        return hidden[torch.arange(len(histories)), index]


class GRU4Rec(SeqEncoder):
    def __init__(self, n_items, dim=64, max_len=50, dropout=0.2, layers=1, **_):
        super().__init__(n_items, dim, max_len, dropout)
        self.gru = nn.GRU(dim, dim, num_layers=layers, batch_first=True,
                          dropout=dropout if layers > 1 else 0.0)
        self.out = nn.Linear(dim, dim)

    def forward(self, tokens):
        hidden, _ = self.gru(self.dropout(self.items(tokens)))
        return self.out(self.dropout(hidden))


class SASRec(SeqEncoder):
    def __init__(self, n_items, dim=64, max_len=50, dropout=0.2, layers=2, heads=2, ffn=4, **_):
        super().__init__(n_items, dim, max_len, dropout)
        self.positions = nn.Embedding(max_len + 1, dim)
        layer = nn.TransformerEncoderLayer(dim, heads, dim * ffn, dropout, batch_first=True, norm_first=True,
                                           activation="gelu")
        self.encoder = nn.TransformerEncoder(layer, layers, norm=nn.LayerNorm(dim), enable_nested_tensor=False)
        nn.init.normal_(self.positions.weight, std=dim ** -0.5)

    def forward(self, tokens):
        n = tokens.shape[1]
        x = self.dropout(self.items(tokens) + self.positions.weight[:n])
        if self.causal:
            mask = torch.ones(n, n, dtype=torch.bool, device=tokens.device).triu(1)
            return self.encoder(x, mask=mask)
        return self.encoder(x, src_key_padding_mask=tokens == 0)


class BERT4Rec(SASRec):
    """Bidirectional Transformer trained with the cloze task; the user state is read at [MASK]."""
    causal = False

    def __init__(self, n_items, dim=64, max_len=50, dropout=0.2, layers=2, heads=2, ffn=4, **_):
        super().__init__(n_items, dim, max_len, dropout, layers, heads, ffn)
        self.head = nn.Sequential(nn.Linear(dim, dim), nn.GELU(), nn.LayerNorm(dim))

    def forward(self, tokens):
        return self.head(super().forward(tokens))


class HSTULayer(nn.Module):
    """One HSTU block (Zhai et al., 2024): pointwise SiLU attention with relative position bias
    and gating, ``Y = f2(Norm(SiLU(QK^T + rab) V / n) * U) + X`` with n = the maximum length."""

    def __init__(self, dim, heads, max_len, dropout):
        super().__init__()
        self.heads, self.head_dim = heads, dim // heads
        self.norm_in = nn.LayerNorm(dim)
        self.uvqk = nn.Linear(dim, 4 * dim)
        self.norm_attn = nn.LayerNorm(dim)
        self.out = nn.Linear(dim, dim)
        self.dropout = nn.Dropout(dropout)
        self.max_len = max_len
        self.rab = nn.Parameter(torch.zeros(heads, 2 * max_len + 1))

    def forward(self, x, valid):
        b, n, d = x.shape
        u, v, q, k = F.silu(self.uvqk(self.norm_in(x))).chunk(4, dim=-1)
        q = q.view(b, n, self.heads, self.head_dim)
        k = k.view(b, n, self.heads, self.head_dim)
        v = v.view(b, n, self.heads, self.head_dim)
        pos = torch.arange(n, device=x.device)
        rel = (pos[:, None] - pos[None, :]).clamp(-self.max_len, self.max_len) + self.max_len
        scores = torch.einsum("bihd,bjhd->bhij", q, k) / math.sqrt(self.head_dim) + self.rab[:, rel]
        mask = torch.ones(n, n, dtype=torch.bool, device=x.device).tril() & valid[:, None, None, :]
        attn = F.silu(scores) * mask / self.max_len  # constant length normaliser, independent of padding
        attn = self.dropout(attn)
        o = torch.einsum("bhij,bjhd->bihd", attn, v).reshape(b, n, d)
        return x + self.out(self.dropout(self.norm_attn(o) * u))


class HSTU(SeqEncoder):
    def __init__(self, n_items, dim=64, max_len=50, dropout=0.2, layers=2, heads=2, **_):
        super().__init__(n_items, dim, max_len, dropout)
        self.positions = nn.Embedding(max_len + 1, dim)
        nn.init.normal_(self.positions.weight, std=dim ** -0.5)
        self.blocks = nn.ModuleList(HSTULayer(dim, heads, max_len + 1, dropout) for _ in range(layers))
        self.norm = nn.LayerNorm(dim)

    def forward(self, tokens):
        n = tokens.shape[1]
        x = self.dropout(self.items(tokens) + self.positions.weight[:n])
        valid = tokens != 0
        for block in self.blocks:
            x = block(x, valid)
        return self.norm(x)


ENCODERS = {"gru4rec": GRU4Rec, "sasrec": SASRec, "bert4rec": BERT4Rec, "hstu": HSTU}
