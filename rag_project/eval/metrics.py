"""Retrieval ranking metrics.

Each function takes `retrieved` (an ordered list of item ids, best first) and
`relevant` (the set of ids that count as correct) and returns a score in [0, 1].
These are the standard IR metrics RAG systems are graded on; computing them is
what separates a measured pipeline from a demo.
"""

from __future__ import annotations

import math
from typing import Iterable, List, Sequence


def recall_at_k(retrieved: Sequence[str], relevant: Iterable[str], k: int) -> float:
    relevant = set(relevant)
    if not relevant:
        return 0.0
    hits = sum(1 for r in retrieved[:k] if r in relevant)
    return hits / len(relevant)


def precision_at_k(retrieved: Sequence[str], relevant: Iterable[str], k: int) -> float:
    relevant = set(relevant)
    if k == 0:
        return 0.0
    hits = sum(1 for r in retrieved[:k] if r in relevant)
    return hits / k


def hit_rate(retrieved: Sequence[str], relevant: Iterable[str], k: int) -> float:
    relevant = set(relevant)
    return 1.0 if any(r in relevant for r in retrieved[:k]) else 0.0


def mrr(retrieved: Sequence[str], relevant: Iterable[str], k: int | None = None) -> float:
    relevant = set(relevant)
    cut = retrieved[:k] if k else retrieved
    for rank, item in enumerate(cut, start=1):
        if item in relevant:
            return 1.0 / rank
    return 0.0


def average_precision(retrieved: Sequence[str], relevant: Iterable[str], k: int | None = None) -> float:
    relevant = set(relevant)
    if not relevant:
        return 0.0
    cut = retrieved[:k] if k else retrieved
    hits, score = 0, 0.0
    for rank, item in enumerate(cut, start=1):
        if item in relevant:
            hits += 1
            score += hits / rank
    return score / min(len(relevant), len(cut)) if hits else 0.0


def ndcg_at_k(retrieved: Sequence[str], relevant: Iterable[str], k: int) -> float:
    relevant = set(relevant)
    dcg = 0.0
    for rank, item in enumerate(retrieved[:k], start=1):
        if item in relevant:
            dcg += 1.0 / math.log2(rank + 1)
    ideal_hits = min(len(relevant), k)
    idcg = sum(1.0 / math.log2(rank + 1) for rank in range(1, ideal_hits + 1))
    return dcg / idcg if idcg else 0.0


def mean(values: List[float]) -> float:
    return sum(values) / len(values) if values else 0.0
