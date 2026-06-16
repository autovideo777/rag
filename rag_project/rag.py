"""High-level convenience API.

Thin wrappers around `KnowledgeBase` + `RagPipeline` for simple programmatic
use. For full control (tracing, caching, reranking config) use those classes
directly.
"""

from __future__ import annotations

from pathlib import Path
from typing import List, Tuple

from .config import RagConfig
from .pipeline import RagPipeline, RagResponse
from .store import KnowledgeBase
from .text_splitter import Chunk


def build_index(docs_dir: Path, index_path: Path, config: RagConfig | None = None) -> int:
    """Build a hybrid index from a directory of .md/.txt docs and persist it."""
    config = config or RagConfig()
    kb = KnowledgeBase.build(Path(docs_dir), config)
    kb.save(Path(index_path))
    return len(kb.chunks)


def retrieve(index_path: Path, question: str, top_k: int | None = None) -> List[Tuple[float, Chunk]]:
    kb = KnowledgeBase.load(Path(index_path))
    return kb.search(question, top_k=top_k)


def answer(index_path: Path, question: str, config: RagConfig | None = None) -> RagResponse:
    pipeline = RagPipeline.load(Path(index_path), config=config)
    return pipeline.query(question)
