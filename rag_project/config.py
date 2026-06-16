"""Central configuration for the RAG pipeline.

Values are resolved with this precedence: explicit kwargs > environment
variables > defaults. Keeping every tunable in one dataclass makes the
pipeline reproducible and easy to expose over the CLI / API.
"""

from __future__ import annotations

import os
from dataclasses import dataclass, field, asdict
from typing import Any, Dict


def _env_int(name: str, default: int) -> int:
    raw = os.getenv(name)
    return int(raw) if raw not in (None, "") else default


def _env_float(name: str, default: float) -> float:
    raw = os.getenv(name)
    return float(raw) if raw not in (None, "") else default


def _env_str(name: str, default: str) -> str:
    raw = os.getenv(name)
    return raw if raw not in (None, "") else default


@dataclass
class RagConfig:
    # ---- chunking ----
    chunk_size: int = field(default_factory=lambda: _env_int("RAG_CHUNK_SIZE", 800))
    chunk_overlap: int = field(default_factory=lambda: _env_int("RAG_CHUNK_OVERLAP", 120))

    # ---- embeddings ----
    # backend: "hashing" (no deps, offline) | "openai" | "sentence-transformers"
    embedding_backend: str = field(default_factory=lambda: _env_str("RAG_EMBEDDING_BACKEND", "hashing"))
    embedding_dim: int = field(default_factory=lambda: _env_int("RAG_EMBEDDING_DIM", 1024))
    embedding_model: str = field(default_factory=lambda: _env_str("RAG_EMBEDDING_MODEL", "text-embedding-3-small"))

    # ---- retrieval ----
    top_k: int = field(default_factory=lambda: _env_int("RAG_TOP_K", 5))
    candidate_k: int = field(default_factory=lambda: _env_int("RAG_CANDIDATE_K", 20))
    rrf_k: int = field(default_factory=lambda: _env_int("RAG_RRF_K", 60))
    # weight of the dense channel in fusion (0=BM25 only, 1=dense only)
    dense_weight: float = field(default_factory=lambda: _env_float("RAG_DENSE_WEIGHT", 0.5))

    # ---- rerank ----
    rerank: bool = field(default_factory=lambda: _env_str("RAG_RERANK", "false").lower() == "true")
    rerank_backend: str = field(default_factory=lambda: _env_str("RAG_RERANK_BACKEND", "llm"))

    # ---- query transformation ----
    multi_query: bool = field(default_factory=lambda: _env_str("RAG_MULTI_QUERY", "false").lower() == "true")
    multi_query_n: int = field(default_factory=lambda: _env_int("RAG_MULTI_QUERY_N", 3))

    # ---- generation ----
    llm_backend: str = field(default_factory=lambda: _env_str("RAG_LLM_BACKEND", "auto"))  # auto|openai|anthropic|none
    llm_model: str = field(default_factory=lambda: _env_str("RAG_MODEL", "gpt-4o-mini"))
    temperature: float = field(default_factory=lambda: _env_float("RAG_TEMPERATURE", 0.2))

    # ---- caching ----
    cache_enabled: bool = field(default_factory=lambda: _env_str("RAG_CACHE", "true").lower() == "true")

    def to_dict(self) -> Dict[str, Any]:
        return asdict(self)

    @classmethod
    def from_dict(cls, data: Dict[str, Any]) -> "RagConfig":
        known = {k: v for k, v in data.items() if k in cls.__dataclass_fields__}
        return cls(**known)
