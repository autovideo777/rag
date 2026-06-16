"""LLM-as-judge answer metrics (faithfulness, answer relevancy).

These require a configured LLM. They return a float in [0, 1], or None when no
LLM is available — so the harness can still report retrieval metrics offline.
The judge is deliberately strict and returns only a number, which we parse.
"""

from __future__ import annotations

import re
from typing import List, Optional


def _score(reply: str) -> Optional[float]:
    m = re.search(r"(\d+(\.\d+)?)", reply or "")
    if not m:
        return None
    val = float(m.group(1))
    if val > 1.0:  # tolerate a 0-10 or 0-100 reply
        val = val / (10.0 if val <= 10 else 100.0)
    return max(0.0, min(1.0, val))


def faithfulness(llm, answer: str, contexts: List[str]) -> Optional[float]:
    """How well is the answer grounded in (entailed by) the retrieved context?"""
    if not getattr(llm, "available", False):
        return None
    ctx = "\n\n".join(f"[{i}] {c}" for i, c in enumerate(contexts, 1))
    prompt = (
        "Rate from 0.0 to 1.0 how fully the ANSWER is supported by the CONTEXT "
        "(1.0 = every claim is grounded; 0.0 = unsupported/contradicted). "
        "Reply with only the number.\n\n"
        f"CONTEXT:\n{ctx}\n\nANSWER:\n{answer}\n\nScore:"
    )
    return _score(llm.complete(prompt, temperature=0.0))


def answer_relevancy(llm, question: str, answer: str) -> Optional[float]:
    """How directly does the answer address the question?"""
    if not getattr(llm, "available", False):
        return None
    prompt = (
        "Rate from 0.0 to 1.0 how directly the ANSWER addresses the QUESTION "
        "(1.0 = fully on-point; 0.0 = irrelevant). Reply with only the number.\n\n"
        f"QUESTION: {question}\n\nANSWER:\n{answer}\n\nScore:"
    )
    return _score(llm.complete(prompt, temperature=0.0))
