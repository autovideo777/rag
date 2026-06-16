"""Shared text utilities: tokenization that handles mixed CJK + latin text."""

from __future__ import annotations

import re
from typing import List

# Latin/numeric words are kept whole; each CJK ideograph is its own token.
_TOKEN_RE = re.compile(r"[a-zA-Z0-9_]+|[一-鿿]")

# A tiny, intentionally conservative English stopword list. Kept small so we
# never drop CJK content and never over-prune short technical queries.
_STOPWORDS = {
    "the", "a", "an", "and", "or", "of", "to", "in", "on", "for", "is", "are",
    "be", "with", "as", "by", "at", "it", "this", "that", "how", "what", "do",
    "does", "i", "you", "we",
}


def tokenize(text: str, drop_stopwords: bool = False) -> List[str]:
    tokens = _TOKEN_RE.findall(text.lower())
    if drop_stopwords:
        tokens = [t for t in tokens if t not in _STOPWORDS]
    return tokens
