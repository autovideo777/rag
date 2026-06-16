"""Dense vector retriever: cosine similarity over an in-memory numpy matrix.

For the corpus sizes this project targets (thousands of chunks) a brute-force
numpy matmul is exact and fast; the interface is drop-in compatible with a
FAISS/HNSW index if you later need approximate search at scale.
"""

from __future__ import annotations

from typing import List, Tuple

import numpy as np

from ..embeddings import Embedder


class DenseIndex:
    def __init__(self, embedder: Embedder, matrix: np.ndarray | None = None):
        self.embedder = embedder
        # rows are L2-normalised, so cosine == dot product.
        self.matrix = matrix if matrix is not None else np.zeros((0, embedder.dim), dtype=np.float32)

    @classmethod
    def build(cls, embedder: Embedder, documents: List[str]) -> "DenseIndex":
        matrix = embedder.embed(documents)
        return cls(embedder, matrix)

    def search(self, query: str, top_k: int = 20) -> List[Tuple[float, int]]:
        if self.matrix.shape[0] == 0:
            return []
        q = self.embedder.embed([query])[0]
        sims = self.matrix @ q  # cosine similarity
        k = min(top_k, sims.shape[0])
        # argpartition for top-k then sort just those k.
        top_idx = np.argpartition(-sims, k - 1)[:k]
        top_idx = top_idx[np.argsort(-sims[top_idx])]
        return [(float(sims[i]), int(i)) for i in top_idx if sims[i] > 0]
