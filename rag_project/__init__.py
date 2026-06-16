"""A dependency-light hybrid RAG toolkit.

Hybrid retrieval (BM25 + dense vectors fused with RRF), optional reranking and
multi-query expansion, citation-grounded generation (Anthropic / OpenAI-compatible),
a retrieval+answer evaluation harness, and CLI / FastAPI / Streamlit surfaces.
"""

from .config import RagConfig
from .pipeline import RagPipeline, RagResponse
from .store import KnowledgeBase

__version__ = "0.2.0"
__all__ = ["RagConfig", "RagPipeline", "RagResponse", "KnowledgeBase"]
