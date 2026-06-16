"""Knowledge base: chunks + persisted retrieval indexes.

On disk an index is a directory:
    index/
      chunks.json     # the chunk records
      vectors.npy     # dense embedding matrix (so API embeddings are paid once)
      meta.json       # embedder backend/dim + build info

BM25 is cheap to rebuild from chunk text, so it is reconstructed on load; the
dense matrix is cached because recomputing it may cost API calls or GPU time.
"""

from __future__ import annotations

import json
from dataclasses import asdict
from pathlib import Path
from typing import List, Tuple

import numpy as np

from .config import RagConfig
from .embeddings import get_embedder
from .retrieval import BM25Index, DenseIndex, HybridRetriever
from .text_splitter import Chunk, load_chunks


class KnowledgeBase:
    def __init__(self, chunks: List[Chunk], config: RagConfig, dense_matrix: np.ndarray | None = None):
        self.chunks = chunks
        self.config = config
        self.embedder = get_embedder(config.embedding_backend, config.embedding_dim, config.embedding_model)
        texts = [c.text for c in chunks]
        self.bm25 = BM25Index(texts)
        if dense_matrix is None:
            dense_matrix = self.embedder.embed(texts)
        self.dense = DenseIndex(self.embedder, dense_matrix)
        self.hybrid = HybridRetriever(
            self.bm25, self.dense, rrf_k=config.rrf_k, dense_weight=config.dense_weight
        )

    # ---- building ----
    @classmethod
    def build(cls, docs_dir: Path, config: RagConfig) -> "KnowledgeBase":
        chunks = load_chunks(docs_dir, chunk_size=config.chunk_size, overlap=config.chunk_overlap)
        if not chunks:
            raise ValueError(f"no .md/.txt documents found under {docs_dir}")
        return cls(chunks, config)

    # ---- retrieval ----
    def search(self, query: str, top_k: int | None = None, candidate_k: int | None = None) -> List[Tuple[float, Chunk]]:
        top_k = top_k or self.config.top_k
        candidate_k = candidate_k or self.config.candidate_k
        hits = self.hybrid.search(query, top_k=top_k, candidate_k=candidate_k)
        return [(score, self.chunks[idx]) for score, idx in hits]

    # ---- persistence ----
    def save(self, path: Path) -> None:
        path = Path(path)
        path.mkdir(parents=True, exist_ok=True)
        (path / "chunks.json").write_text(
            json.dumps([asdict(c) for c in self.chunks], ensure_ascii=False, indent=2), encoding="utf-8"
        )
        np.save(path / "vectors.npy", self.dense.matrix)
        meta = {
            "config": self.config.to_dict(),
            "embedding_backend": self.embedder.name,
            "embedding_dim": int(self.dense.matrix.shape[1]) if self.dense.matrix.size else self.config.embedding_dim,
            "num_chunks": len(self.chunks),
        }
        (path / "meta.json").write_text(json.dumps(meta, ensure_ascii=False, indent=2), encoding="utf-8")

    @classmethod
    def load(cls, path: Path, config: RagConfig | None = None) -> "KnowledgeBase":
        path = Path(path)
        meta = json.loads((path / "meta.json").read_text(encoding="utf-8"))
        config = config or RagConfig.from_dict(meta.get("config", {}))
        chunks = [Chunk(**item) for item in json.loads((path / "chunks.json").read_text(encoding="utf-8"))]
        dense_matrix = np.load(path / "vectors.npy")
        return cls(chunks, config, dense_matrix=dense_matrix)
