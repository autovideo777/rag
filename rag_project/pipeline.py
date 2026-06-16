"""End-to-end RAG pipeline orchestration.

    query
      │  (optional) multi-query expansion via LLM / lexical
      ▼
  hybrid retrieval  (BM25 + dense, fused with RRF)  ── per expanded query, re-fused
      ▼
  (optional) rerank  (heuristic / cross-encoder / LLM)  → top-k
      ▼
  grounded generation  (cite [n] sources)  + extractive fallback

Every stage is timed and reported in the result `trace`, and answered queries
are cached. This is the object the CLI, API, and UI all call.
"""

from __future__ import annotations

import time
from dataclasses import dataclass, field
from pathlib import Path
from typing import Any, Dict, List, Tuple

from .cache import QueryCache
from .config import RagConfig
from .llm import LLMClient
from .query_transform import expand_queries
from .rerank import get_reranker
from .retrieval.hybrid import reciprocal_rank_fusion
from .store import KnowledgeBase
from .text_splitter import Chunk

Candidate = Tuple[float, Chunk]


@dataclass
class RetrievedChunk:
    score: float
    text: str
    source: str
    chunk_id: str


@dataclass
class RagResponse:
    question: str
    answer: str
    contexts: List[RetrievedChunk]
    trace: Dict[str, Any] = field(default_factory=dict)

    def to_dict(self) -> Dict[str, Any]:
        return {
            "question": self.question,
            "answer": self.answer,
            "contexts": [vars(c) for c in self.contexts],
            "trace": self.trace,
        }


class RagPipeline:
    def __init__(self, kb: KnowledgeBase, config: RagConfig | None = None):
        self.kb = kb
        self.config = config or kb.config
        self.llm = LLMClient(self.config.llm_backend, self.config.llm_model, self.config.temperature)
        self.reranker = get_reranker(self.config.rerank_backend, llm=self.llm) if self.config.rerank else None
        self.cache = QueryCache(enabled=self.config.cache_enabled)

    @classmethod
    def load(cls, index_path: Path, config: RagConfig | None = None) -> "RagPipeline":
        kb = KnowledgeBase.load(index_path, config=config)
        return cls(kb, config=config or kb.config)

    def _retrieve(self, question: str) -> Tuple[List[Candidate], Dict[str, Any]]:
        cfg = self.config
        timing: Dict[str, float] = {}

        # 1) query expansion
        t = time.perf_counter()
        queries = (
            expand_queries(question, cfg.multi_query_n, llm=self.llm)
            if cfg.multi_query
            else [question]
        )
        timing["expand_ms"] = round((time.perf_counter() - t) * 1000, 1)

        # 2) hybrid retrieval per query, then fuse the per-query rankings
        t = time.perf_counter()
        per_query_rankings: List[List[int]] = []
        for q in queries:
            hits = self.kb.hybrid.search(q, top_k=cfg.candidate_k, candidate_k=cfg.candidate_k)
            per_query_rankings.append([idx for _, idx in hits])
        if len(per_query_rankings) == 1:
            fused_ids = per_query_rankings[0][: cfg.candidate_k]
        else:
            fused_ids = [idx for _, idx in reciprocal_rank_fusion(per_query_rankings, k=cfg.rrf_k)][: cfg.candidate_k]
        candidates: List[Candidate] = [(1.0 / (rank + 1), self.kb.chunks[idx]) for rank, idx in enumerate(fused_ids)]
        timing["retrieve_ms"] = round((time.perf_counter() - t) * 1000, 1)

        # 3) rerank (optional), else take the top-k from fusion
        t = time.perf_counter()
        if self.reranker is not None:
            results = self.reranker.rerank(question, candidates, top_k=cfg.top_k)
        else:
            results = candidates[: cfg.top_k]
        timing["rerank_ms"] = round((time.perf_counter() - t) * 1000, 1)

        trace = {
            "queries": queries,
            "candidates": len(candidates),
            "reranked": self.reranker is not None,
            "timing_ms": timing,
        }
        return results, trace

    def retrieve(self, question: str) -> List[Candidate]:
        results, _ = self._retrieve(question)
        return results

    def query(self, question: str, generate: bool = True) -> RagResponse:
        cfg = self.config
        signature = {
            "top_k": cfg.top_k,
            "candidate_k": cfg.candidate_k,
            "dense_weight": cfg.dense_weight,
            "rerank": cfg.rerank,
            "multi_query": cfg.multi_query,
            "generate": generate,
            "llm": f"{self.llm.backend}:{self.llm.model}" if generate else "none",
        }
        key = QueryCache.make_key(question, signature)
        cached = self.cache.get(key)
        if cached is not None:
            cached.trace = {**cached.trace, "cache": "hit"}
            return cached

        results, trace = self._retrieve(question)

        t = time.perf_counter()
        answer = self.llm.answer(question, results) if generate else ""
        trace["timing_ms"]["generate_ms"] = round((time.perf_counter() - t) * 1000, 1)
        trace["cache"] = "miss"
        trace["llm_backend"] = self.llm.backend if generate else "none"

        contexts = [
            RetrievedChunk(score=round(s, 4), text=c.text, source=c.source, chunk_id=c.id)
            for s, c in results
        ]
        response = RagResponse(question=question, answer=answer, contexts=contexts, trace=trace)
        self.cache.set(key, response)
        return response
