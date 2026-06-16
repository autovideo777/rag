"""Hybrid retrieval = BM25 (sparse) + dense vectors (semantic), combined with
Reciprocal Rank Fusion.

RRF fuses rankings instead of raw scores, so it needs no score normalisation
across heterogeneous retrievers -- a document's contribution is 1/(k + rank).
This is the same fusion used by Elastic/Weaviate hybrid search and is robust
because it only trusts *order*, not the (incomparable) BM25 vs cosine scales.
"""

from __future__ import annotations

from typing import Dict, List, Tuple

from .bm25 import BM25Index
from .dense import DenseIndex


def reciprocal_rank_fusion(
    ranked_lists: List[List[int]],
    weights: List[float] | None = None,
    k: int = 60,
) -> List[Tuple[float, int]]:
    """Fuse several ranked lists of document ids into one. Returns (score, id)."""
    weights = weights or [1.0] * len(ranked_lists)
    fused: Dict[int, float] = {}
    for ranking, weight in zip(ranked_lists, weights):
        for rank, doc_id in enumerate(ranking):
            fused[doc_id] = fused.get(doc_id, 0.0) + weight * (1.0 / (k + rank + 1))
    return sorted(((s, d) for d, s in fused.items()), key=lambda x: x[0], reverse=True)


class HybridRetriever:
    def __init__(
        self,
        bm25: BM25Index,
        dense: DenseIndex,
        rrf_k: int = 60,
        dense_weight: float = 0.5,
    ):
        self.bm25 = bm25
        self.dense = dense
        self.rrf_k = rrf_k
        self.dense_weight = dense_weight

    def search(self, query: str, top_k: int = 5, candidate_k: int = 20) -> List[Tuple[float, int]]:
        bm25_ids = [doc_id for _, doc_id in self.bm25.search(query, top_k=candidate_k)]
        dense_ids = [doc_id for _, doc_id in self.dense.search(query, top_k=candidate_k)]
        weights = [1.0 - self.dense_weight, self.dense_weight]
        fused = reciprocal_rank_fusion([bm25_ids, dense_ids], weights=weights, k=self.rrf_k)
        return fused[:top_k]
