"""Item encoder (design doc 5.5) and causal Transformer user model (design doc 6.1).

e_i = ID(i) + sum_l SID_l(s_i,l) + P c_i, each branch switchable. The same table embeds history
tokens and scores the whole catalog (input and output sides share weights).
"""
from __future__ import annotations

import math

import torch
from torch import nn
from torch.nn import functional as F

from mmrr.v3.user_model.data import FIRST_ITEM, PAD, UNKNOWN

NEG = -1e9


class ItemEncoder(nn.Module):
    def __init__(self, n_rows: int, width: int, *, use_id: bool, id_index: torch.Tensor | None,
                 content: torch.Tensor | None, codes: torch.Tensor | None, codebook_size: int):
        super().__init__()
        self.n_rows, self.width = n_rows, width
        self.use_id = use_id
        if use_id:
            self.id_emb = nn.Embedding(n_rows, width, padding_idx=PAD)
            nn.init.normal_(self.id_emb.weight, std=0.02)
            with torch.no_grad():
                self.id_emb.weight[PAD].zero_()
            self.register_buffer("id_index", id_index.long(), persistent=True)
        self.use_content = content is not None
        if self.use_content:
            self.register_buffer("content", content.float(), persistent=False)
            self.proj = nn.Linear(content.shape[1], width, bias=False)
            nn.init.normal_(self.proj.weight, std=1.0 / math.sqrt(content.shape[1]) * 0.1)
        self.use_sid = codes is not None
        if self.use_sid:
            self.register_buffer("codes", codes.long(), persistent=False)
            self.sid_emb = nn.ModuleList(nn.Embedding(codebook_size + 1, width, padding_idx=0)
                                         for _ in range(codes.shape[1]))
            for table in self.sid_emb:
                nn.init.normal_(table.weight, std=0.02)
                with torch.no_grad():
                    table.weight[0].zero_()

    def has_id(self) -> torch.Tensor:
        """Rows that own an ID embedding (frequency >= tau), as a bool mask over rows."""
        if not self.use_id:
            return torch.zeros(self.n_rows, dtype=torch.bool, device=self._device())
        return self.id_index >= FIRST_ITEM

    def _device(self):
        return next(self.parameters()).device

    def forward(self, id_keep: torch.Tensor | None = None) -> torch.Tensor:
        """The full table (n_rows, width); ``id_keep`` (n_rows,) bool drops ID embeddings (ID dropout)."""
        table = torch.zeros(self.n_rows, self.width, device=self._device())
        if self.use_id:
            ids = self.id_emb(self.id_index)
            if id_keep is not None:
                ids = ids * id_keep[:, None].to(ids.dtype)
            table = table + ids
        if self.use_content:
            table = table + self.proj(self.content)
        if self.use_sid:
            for level, emb in enumerate(self.sid_emb):
                table = table + emb(self.codes[:, level])
        mask = torch.ones(self.n_rows, 1, device=table.device)
        mask[PAD] = 0
        return table * mask


class InterestHead(nn.Module):
    """K learnable queries pool the hidden states causally (MIND / ComiRec style)."""

    def __init__(self, width: int, k: int):
        super().__init__()
        self.k = k
        self.queries = nn.Parameter(torch.randn(k, width) * 0.02)
        self.key = nn.Linear(width, width, bias=False)
        self.value = nn.Linear(width, width, bias=False)
        self.norm = nn.LayerNorm(width)

    def forward(self, hidden: torch.Tensor) -> torch.Tensor:
        """hidden (B, T, d) -> interests (B, T, K, d); position t pools positions <= t."""
        b, t, d = hidden.shape
        logits = torch.einsum("kd,btd->bkt", self.queries, self.key(hidden)) / math.sqrt(d)
        causal = torch.ones(t, t, dtype=torch.bool, device=hidden.device).tril()
        logits = logits[:, :, None, :].expand(b, self.k, t, t).masked_fill(~causal, float("-inf"))
        weights = torch.softmax(logits, dim=-1)
        pooled = torch.einsum("bkqs,bsd->bqkd", weights, self.value(hidden))
        return self.norm(pooled)


class SeqUserModel(nn.Module):
    def __init__(self, encoder: ItemEncoder, *, width: int, layers: int, heads: int, ffn_mult: int,
                 dropout: float, max_len: int, interest_heads: int, aux_codebook: int = 0,
                 normalize: bool = False):
        super().__init__()
        self.encoder = encoder
        self.width = width
        self.normalize = normalize
        self.pos = nn.Embedding(max_len, width)
        nn.init.normal_(self.pos.weight, std=0.02)
        layer = nn.TransformerEncoderLayer(width, heads, width * ffn_mult, dropout, activation="gelu",
                                           batch_first=True, norm_first=True)
        self.blocks = nn.TransformerEncoder(layer, layers, enable_nested_tensor=False)
        self.final_norm = nn.LayerNorm(width)
        self.emb_dropout = nn.Dropout(dropout)
        self.interest = InterestHead(width, interest_heads) if interest_heads > 0 else None
        self.aux = nn.Linear(width, aux_codebook) if aux_codebook > 0 else None

    def hidden(self, tokens: torch.Tensor, table: torch.Tensor) -> torch.Tensor:
        """tokens (B, T) right-padded rows -> hidden states (B, T, d) under a causal mask."""
        t = tokens.shape[1]
        x = table[tokens] + self.pos.weight[:t][None]
        x = self.emb_dropout(x)
        mask = nn.Transformer.generate_square_subsequent_mask(t, device=tokens.device)
        h = self.blocks(x, mask=mask, is_causal=True)
        return self.final_norm(h)

    def head(self, x: torch.Tensor) -> torch.Tensor:
        """User-side scoring vector: L2-normalised under cosine scoring, unchanged under dot scoring."""
        return F.normalize(x, dim=-1) if self.normalize else x

    def out_table(self, table: torch.Tensor) -> torch.Tensor:
        """Output-side item vectors: the shared table, L2-normalised under cosine scoring."""
        return F.normalize(table, dim=-1) if self.normalize else table

    @torch.no_grad()
    def encode(self, tokens: torch.Tensor, lengths: torch.Tensor, table: torch.Tensor):
        """Inference: short vector at the last valid position and K interests over the whole history,
        both already in scoring space (dot them with ``out_table``)."""
        h = self.hidden(tokens, table)
        last = (lengths - 1).clamp(min=0)
        rows = torch.arange(len(tokens), device=tokens.device)
        short = h[rows, last]
        if self.interest is None:
            interests = short[:, None, :]
        else:
            interests = self.interest(h)[rows, last]
        return self.head(short), self.head(interests)


# ---------------------------------------------------------------- losses

def blocked_pairs(sequences: list[torch.Tensor], owner: torch.Tensor, targets: torch.Tensor):
    """(position, catalog index) pairs to drop from each softmax denominator: the other items the
    position's user watched anywhere in the sequence (design doc 6.2, "mask watched items").

    sequences: per batch row, the user's rows; owner (M,) batch row of each supervised position;
    targets (M,) target rows. Returns two LongTensors of equal length (catalog index = row - 2)."""
    lengths = torch.as_tensor([len(s) for s in sequences], device=targets.device)
    flat = torch.cat(sequences).to(targets.device)
    offsets = torch.cumsum(lengths, 0) - lengths
    counts = lengths[owner]
    pos = torch.repeat_interleave(torch.arange(len(owner), device=targets.device), counts)
    start = torch.repeat_interleave(offsets[owner], counts)
    within = torch.arange(len(pos), device=targets.device) - torch.repeat_interleave(
        torch.cumsum(counts, 0) - counts, counts)
    items = flat[start + within]
    keep = (items != targets[pos]) & (items >= FIRST_ITEM)
    return pos[keep], items[keep] - FIRST_ITEM


def softmax_ce(queries: torch.Tensor, table: torch.Tensor, targets: torch.Tensor,
               blocked: tuple[torch.Tensor, torch.Tensor] | None, label_smoothing: float = 0.0,
               scale: float = 1.0) -> torch.Tensor:
    """Full-catalog softmax CE. queries (M, d), table (n_rows, d), targets rows (M,);
    blocked = (position, catalog index) pairs removed from the denominator (see blocked_pairs);
    scale = 1 / temperature under cosine scoring."""
    logits = queries @ table[FIRST_ITEM:].T                      # (M, N)
    if scale != 1.0:
        logits = logits * scale
    index = targets - FIRST_ITEM
    if blocked is not None and len(blocked[0]):
        # duplicates (an item watched twice) are harmless: every write puts the same value
        logits = logits.index_put(blocked, torch.tensor(NEG, dtype=logits.dtype, device=logits.device))
    logits = logits.float()
    if label_smoothing <= 0:
        return torch.nn.functional.cross_entropy(logits, index)
    logp = torch.log_softmax(logits, dim=-1)
    nll = -logp.gather(1, index[:, None]).squeeze(1)
    total = logp.sum(1)
    n = torch.full((len(index),), float(logp.shape[1]), device=logp.device)
    if blocked is not None and len(blocked[0]):
        pairs = torch.unique(torch.stack(blocked), dim=1)
        total = total - torch.zeros_like(total).index_add(0, pairs[0], logp[pairs[0], pairs[1]])
        n = n - torch.zeros_like(n).index_add(0, pairs[0], torch.ones(pairs.shape[1], device=n.device))
    smooth = -total / n.clamp(min=1)
    return ((1 - label_smoothing) * nll + label_smoothing * smooth).mean()


def sampled_bce(queries: torch.Tensor, table: torch.Tensor, targets: torch.Tensor, negatives: int,
                generator: torch.Generator, scale: float = 1.0) -> torch.Tensor:
    """SASRec-style BCE with uniform negatives over catalog rows (the ablation control)."""
    pos = (queries * table[targets]).sum(-1) * scale
    n_items = table.shape[0] - FIRST_ITEM
    neg_rows = torch.randint(0, n_items, (len(targets), negatives), generator=generator).to(targets.device)
    neg_rows = neg_rows + FIRST_ITEM
    neg = torch.einsum("md,mnd->mn", queries, table[neg_rows]) * scale
    valid = (neg_rows != targets[:, None]).float()
    loss = F.softplus(-pos) + (F.softplus(neg) * valid).sum(1)
    return loss.mean()


def pick_interest(interests: torch.Tensor, table: torch.Tensor, targets: torch.Tensor) -> torch.Tensor:
    """interests (M, K, d) -> the interest closest to each target (M, d), hard selection."""
    with torch.no_grad():
        scores = torch.einsum("mkd,md->mk", interests, table[targets])
        best = scores.argmax(dim=1)
    return interests[torch.arange(len(targets), device=targets.device), best]


__all__ = ["ItemEncoder", "InterestHead", "SeqUserModel", "blocked_pairs", "softmax_ce", "sampled_bce",
           "pick_interest", "PAD", "UNKNOWN", "FIRST_ITEM"]
