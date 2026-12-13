"""Multimodal video vectors and an ordered next-item user encoder."""
from __future__ import annotations

import torch
import torch.nn.functional as F
from torch import nn

PAD, UNKNOWN, FIRST_ITEM = 0, 1, 2


class TwoTower(nn.Module):
    def __init__(self, n_items, length, width, heads, layers, dropout, id_dropout, features):
        super().__init__()
        self.features = features
        self.id_dropout = id_dropout
        self.title_projection = nn.Linear(512, width, bias=False)
        self.cover_projection = nn.Linear(512, width, bias=False)
        self.item_id = nn.Embedding(n_items + FIRST_ITEM, width, padding_idx=PAD)
        self.positions = nn.Embedding(length, width)
        layer = nn.TransformerEncoderLayer(width, heads, width * 2, dropout,
                                           batch_first=True, norm_first=True)
        self.encoder = nn.TransformerEncoder(layer, layers, norm=nn.LayerNorm(width),
                                             enable_nested_tensor=False)
        self.user_projection = nn.Linear(width, width, bias=False)
        nn.init.normal_(self.item_id.weight, std=width ** -0.5)
        nn.init.normal_(self.positions.weight, std=width ** -0.5)

    def videos(self, rows, title, cover, mask, seen):
        title_present, cover_present = mask[rows].unbind(dim=-1)
        content_present = title_present | cover_present
        id_present = seen[rows]
        if self.features == "content":
            id_present = torch.zeros_like(id_present)
        if self.features == "id":
            content_present = torch.zeros_like(content_present)
        if self.training and self.id_dropout and self.features == "multimodal":
            id_present = id_present & (~content_present | (torch.rand_like(rows, dtype=torch.float32) >= self.id_dropout))

        content = 0
        if self.features != "id":
            title_vector = F.normalize(self.title_projection(title[rows]), dim=-1)
            cover_vector = F.normalize(self.cover_projection(cover[rows]), dim=-1)
            content = title_vector * title_present[..., None] + cover_vector * cover_present[..., None]
            content = F.normalize(content, dim=-1)
        identity = F.normalize(self.item_id(rows), dim=-1) * id_present[..., None]
        return F.normalize(identity + content, dim=-1), id_present | content_present

    def users(self, history, valid):
        # Let empty queries attend to one placeholder, then return a zero vector for fallback.
        padding = ~valid
        padding[:, 0] &= valid.any(dim=1)
        positions = self.positions.weight[:history.shape[1]]
        encoded = self.encoder(history + positions, src_key_padding_mask=padding)
        pooled = (encoded * valid[..., None]).sum(dim=1) / valid.sum(dim=1, keepdim=True).clamp_min(1)
        return F.normalize(self.user_projection(pooled), dim=-1), valid.any(dim=1)


def in_batch_loss(users, videos, targets, known, temperature):
    """Each item gets one column. Mask other known positives for the same user."""
    ids, labels = targets.unique(sorted=True, return_inverse=True)
    logits = (users @ videos.T) / temperature
    columns = torch.searchsorted(ids, known).clamp(max=len(ids) - 1)
    batch, positions = (ids[columns] == known).nonzero(as_tuple=True)
    excluded = torch.zeros_like(logits, dtype=torch.bool)
    excluded[batch, columns[batch, positions]] = True
    excluded.scatter_(1, labels[:, None], False)
    return F.cross_entropy(logits.masked_fill(excluded, -torch.inf), labels)
