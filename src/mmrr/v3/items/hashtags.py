"""Hashtags from MicroLens titles (design doc 5.1): parse, vocabulary, bag of words.

Titles look like ``"body text # comic # Two Yuan"``: everything after a ``#`` up to the next ``#``
is one tag, lower-cased with whitespace removed (``"twoyuan"``). Tags used by at least
``min_videos`` catalog videos form the vocabulary; the rest map to ``UNK`` (column 0).
Titles are catalog content known before any interaction, so the vocabulary may use every video.
"""
from __future__ import annotations

import re
from collections import Counter
from typing import Iterable, Mapping, Sequence

import numpy as np

UNK = "<unk>"
MAX_TAG_CHARS = 40
_SPACE = re.compile(r"\s+")
_EDGE = ".,!?;:'\"()[]{}<>~*`|\\/-_+=@$%^&，。！？；：、“”‘’（）【】《》…·"


def normalize_tag(raw: str) -> str:
    return _SPACE.sub("", raw).lower().strip(_EDGE)


def parse_title(title: str) -> tuple[str, list[str]]:
    """Return (title body without tags, ordered unique normalized tags)."""
    body, *parts = (title or "").split("#")
    tags, seen = [], set()
    for part in parts:
        tag = normalize_tag(part)
        if tag and len(tag) <= MAX_TAG_CHARS and tag not in seen:
            seen.add(tag)
            tags.append(tag)
    return " ".join(body.split()), tags


def build_vocab(tag_lists: Iterable[Sequence[str]], min_videos: int) -> list[str]:
    """Index 0 is UNK; the rest are tags in >= min_videos videos, most frequent first, ties by name."""
    counts = Counter(tag for tags in tag_lists for tag in set(tags))
    kept = sorted((t for t, c in counts.items() if c >= min_videos), key=lambda t: (-counts[t], t))
    return [UNK, *kept]


def bag_of_words(tag_lists: Sequence[Sequence[str]], vocab: Sequence[str]):
    """Binary (N, V) CSR matrix; out-of-vocabulary tags set the UNK column."""
    from scipy import sparse

    index: Mapping[str, int] = {tag: i for i, tag in enumerate(vocab)}
    rows, cols = [], []
    for row, tags in enumerate(tag_lists):
        columns = sorted({index.get(tag, 0) for tag in tags})
        rows.extend([row] * len(columns))
        cols.extend(columns)
    data = np.ones(len(rows), dtype=np.float32)
    return sparse.csr_matrix((data, (rows, cols)), shape=(len(tag_lists), len(vocab)), dtype=np.float32)


def vocab_ids(tags: Sequence[str], vocab_index: Mapping[str, int]) -> list[int]:
    """In-vocabulary tag ids (UNK dropped), in title order."""
    return [vocab_index[t] for t in tags if t in vocab_index and vocab_index[t] != 0]
