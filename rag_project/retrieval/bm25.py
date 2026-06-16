"""Okapi BM25 sparse retriever.

BM25 is the workhorse lexical ranker: it rewards rare query terms (idf) and
saturates term frequency (k1) while normalising for document length (b). It is
the sparse half of the hybrid retriever and excels at exact keyword / code /
identifier matches that dense embeddings often blur.
"""

from __future__ import annotations

import math
from collections import Counter, defaultdict
from typing import Dict, List, Tuple

from ..text import tokenize


class BM25Index:
    def __init__(self, documents: List[str], k1: float = 1.5, b: float = 0.75):
        self.k1 = k1
        self.b = b
        self._docs_tokens: List[List[str]] = [tokenize(doc, drop_stopwords=True) for doc in documents]
        self._doc_len = [len(toks) for toks in self._docs_tokens]
        self._avgdl = (sum(self._doc_len) / len(self._doc_len)) if self._doc_len else 0.0
        self._n = len(self._docs_tokens)

        self._df: Dict[str, int] = defaultdict(int)
        self._tf: List[Counter] = []
        for toks in self._docs_tokens:
            counts = Counter(toks)
            self._tf.append(counts)
            for term in counts:
                self._df[term] += 1

    def _idf(self, term: str) -> float:
        # BM25+ style idf, always positive to avoid negative scores.
        df = self._df.get(term, 0)
        return math.log(1 + (self._n - df + 0.5) / (df + 0.5))

    def scores(self, query: str) -> List[float]:
        q_terms = tokenize(query, drop_stopwords=True)
        scores = [0.0] * self._n
        for term in q_terms:
            if term not in self._df:
                continue
            idf = self._idf(term)
            for idx in range(self._n):
                tf = self._tf[idx].get(term, 0)
                if tf == 0:
                    continue
                denom = tf + self.k1 * (1 - self.b + self.b * self._doc_len[idx] / (self._avgdl or 1))
                scores[idx] += idf * (tf * (self.k1 + 1)) / denom
        return scores

    def search(self, query: str, top_k: int = 20) -> List[Tuple[float, int]]:
        scores = self.scores(query)
        ranked = sorted(
            ((s, i) for i, s in enumerate(scores) if s > 0),
            key=lambda x: x[0],
            reverse=True,
        )
        return ranked[:top_k]
