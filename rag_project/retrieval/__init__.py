"""Retrieval backends: sparse (BM25), dense (vector), and hybrid (RRF)."""

from .bm25 import BM25Index
from .dense import DenseIndex
from .hybrid import HybridRetriever, reciprocal_rank_fusion

__all__ = ["BM25Index", "DenseIndex", "HybridRetriever", "reciprocal_rank_fusion"]
