import json
import math
import re
from collections import Counter, defaultdict
from dataclasses import asdict
from pathlib import Path
from typing import Dict, Iterable, List, Tuple

from .text_splitter import Chunk


TOKEN_RE = re.compile(r"[a-zA-Z0-9_]+|[\u4e00-\u9fff]")


def tokenize(text: str) -> List[str]:
    return TOKEN_RE.findall(text.lower())


class TfidfIndex:
    def __init__(self, chunks: Iterable[Chunk]):
        self.chunks = list(chunks)
        self._doc_freq: Dict[str, int] = defaultdict(int)
        self._vectors: List[Dict[str, float]] = []
        self._norms: List[float] = []
        self._build()

    def _idf(self, term: str) -> float:
        n_docs = max(1, len(self.chunks))
        return math.log((1 + n_docs) / (1 + self._doc_freq.get(term, 0))) + 1.0

    def _build(self) -> None:
        tokenized = [tokenize(chunk.text) for chunk in self.chunks]
        for tokens in tokenized:
            for term in set(tokens):
                self._doc_freq[term] += 1

        for tokens in tokenized:
            counts = Counter(tokens)
            total = max(1, len(tokens))
            vector = {term: (count / total) * self._idf(term) for term, count in counts.items()}
            norm = math.sqrt(sum(weight * weight for weight in vector.values()))
            self._vectors.append(vector)
            self._norms.append(norm)

    def _query_vector(self, query: str) -> Tuple[Dict[str, float], float]:
        tokens = tokenize(query)
        counts = Counter(tokens)
        total = max(1, len(tokens))
        vector = {term: (count / total) * self._idf(term) for term, count in counts.items()}
        norm = math.sqrt(sum(weight * weight for weight in vector.values()))
        return vector, norm

    def search(self, query: str, top_k: int = 4) -> List[Tuple[float, Chunk]]:
        query_vector, query_norm = self._query_vector(query)
        if query_norm == 0:
            return []

        scored: List[Tuple[float, int]] = []
        for idx, vector in enumerate(self._vectors):
            norm = self._norms[idx]
            if norm == 0:
                continue
            score = 0.0
            for term, q_weight in query_vector.items():
                score += q_weight * vector.get(term, 0.0)
            score /= query_norm * norm
            if score > 0:
                scored.append((score, idx))

        scored.sort(key=lambda item: item[0], reverse=True)
        return [(score, self.chunks[idx]) for score, idx in scored[:top_k]]

    def save(self, path: Path) -> None:
        path.parent.mkdir(parents=True, exist_ok=True)
        payload = {"chunks": [asdict(chunk) for chunk in self.chunks]}
        path.write_text(json.dumps(payload, ensure_ascii=False, indent=2), encoding="utf-8")

    @classmethod
    def load(cls, path: Path) -> "TfidfIndex":
        payload = json.loads(path.read_text(encoding="utf-8"))
        chunks = [Chunk(**item) for item in payload["chunks"]]
        return cls(chunks)

