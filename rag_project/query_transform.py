"""Query transformation (RAG-Fusion style multi-query expansion).

A single user query often misses relevant chunks that are phrased differently.
We generate several rewrites, retrieve for each, and fuse the rankings with RRF.
With an LLM we get true paraphrases; offline we fall back to lightweight
lexical variants so the feature still works in CI / demos.
"""

from __future__ import annotations

from typing import List

from .text import tokenize


def expand_queries(query: str, n: int, llm=None) -> List[str]:
    """Return [original, *rewrites] with at most n+1 entries (deduped)."""
    variants = [query]
    if llm is not None and getattr(llm, "available", False):
        variants.extend(_llm_rewrites(query, n, llm))
    else:
        variants.extend(_lexical_rewrites(query))
    # dedupe, preserve order, cap length
    seen, out = set(), []
    for q in variants:
        key = q.strip().lower()
        if key and key not in seen:
            seen.add(key)
            out.append(q.strip())
        if len(out) >= n + 1:
            break
    return out


def _llm_rewrites(query: str, n: int, llm) -> List[str]:
    prompt = (
        f"Generate {n} alternative search queries that capture different phrasings "
        f"or sub-aspects of the question below. One per line, no numbering.\n\n"
        f"Question: {query}"
    )
    reply = llm.complete(prompt, temperature=0.3)
    return [line.strip(" -*\t") for line in (reply or "").splitlines() if line.strip()]


def _lexical_rewrites(query: str) -> List[str]:
    """Offline fallback: a keyword-only variant (drops stopwords/punctuation)."""
    keywords = tokenize(query, drop_stopwords=True)
    out = []
    if keywords:
        out.append(" ".join(keywords))
    return out
