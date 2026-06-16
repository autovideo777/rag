"""Reranking: re-score the retrieved candidates with a sharper relevance model.

The retrieve-broad-then-rerank-precise pattern (e.g. fetch top-20, rerank to
top-5) is the single biggest precision win in production RAG. Three pluggable
backends are provided, from zero-dep to strongest:

  - "heuristic"     : query-term coverage + fusion score (no deps, deterministic)
  - "cross-encoder" : a sentence-transformers CrossEncoder (optional dep)
  - "llm"           : pointwise relevance scoring by the generation LLM
"""

from __future__ import annotations

from typing import List, Protocol, Tuple

from .text import tokenize
from .text_splitter import Chunk

Candidate = Tuple[float, Chunk]


class Reranker(Protocol):
    def rerank(self, query: str, candidates: List[Candidate], top_k: int) -> List[Candidate]:
        ...


class HeuristicReranker:
    """Blends the original fusion score with the fraction of distinct query
    terms that appear in the chunk. Cheap, offline, and a sane default."""

    def rerank(self, query: str, candidates: List[Candidate], top_k: int) -> List[Candidate]:
        q_terms = set(tokenize(query, drop_stopwords=True))
        if not q_terms or not candidates:
            return candidates[:top_k]
        base = max((s for s, _ in candidates), default=1.0) or 1.0
        rescored = []
        for score, chunk in candidates:
            doc_terms = set(tokenize(chunk.text, drop_stopwords=True))
            coverage = len(q_terms & doc_terms) / len(q_terms)
            blended = 0.5 * (score / base) + 0.5 * coverage
            rescored.append((blended, chunk))
        rescored.sort(key=lambda x: x[0], reverse=True)
        return rescored[:top_k]


class CrossEncoderReranker:  # pragma: no cover - optional dep
    def __init__(self, model: str = "cross-encoder/ms-marco-MiniLM-L-6-v2"):
        try:
            from sentence_transformers import CrossEncoder
        except ImportError as exc:
            raise RuntimeError("pip install 'minimal-rag-project[st]' for the cross-encoder reranker") from exc
        self._model = CrossEncoder(model)

    def rerank(self, query: str, candidates: List[Candidate], top_k: int) -> List[Candidate]:
        if not candidates:
            return []
        pairs = [(query, chunk.text) for _, chunk in candidates]
        scores = self._model.predict(pairs)
        rescored = [(float(s), chunk) for s, (_, chunk) in zip(scores, candidates)]
        rescored.sort(key=lambda x: x[0], reverse=True)
        return rescored[:top_k]


class LLMReranker:
    """Pointwise LLM relevance scoring (0-10). Falls back to heuristic if no LLM
    is configured so the pipeline never hard-fails."""

    def __init__(self, llm):
        self._llm = llm
        self._fallback = HeuristicReranker()

    def rerank(self, query: str, candidates: List[Candidate], top_k: int) -> List[Candidate]:
        if not self._llm.available or not candidates:
            return self._fallback.rerank(query, candidates, top_k)
        rescored: List[Candidate] = []
        for _, chunk in candidates:
            prompt = (
                "Rate from 0 to 10 how relevant the passage is to the question. "
                "Reply with only the number.\n\n"
                f"Question: {query}\nPassage: {chunk.text[:1000]}\nScore:"
            )
            reply = self._llm.complete(prompt, temperature=0.0)
            rescored.append((_parse_score(reply), chunk))
        rescored.sort(key=lambda x: x[0], reverse=True)
        return rescored[:top_k]


def _parse_score(text: str) -> float:
    import re

    match = re.search(r"\d+(\.\d+)?", text or "")
    return float(match.group()) if match else 0.0


def get_reranker(backend: str, llm=None) -> Reranker:
    backend = (backend or "heuristic").lower()
    if backend == "heuristic":
        return HeuristicReranker()
    if backend in {"cross-encoder", "ce"}:
        return CrossEncoderReranker()
    if backend == "llm":
        return LLMReranker(llm)
    raise ValueError(f"unknown rerank backend: {backend!r}")
