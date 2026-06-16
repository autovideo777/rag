"""FastAPI service exposing the RAG pipeline over REST.

    uvicorn rag_project.api:app --reload

Endpoints:
    GET  /health           liveness + index status
    POST /query            {question, top_k?, rerank?, multi_query?, generate?}
    POST /ingest           {docs_dir, index_path} -> rebuild the index
    GET  /stats            cache statistics

The pipeline is loaded once and reused across requests. Install with the API
extra: pip install 'minimal-rag-project[api]'.
"""

from __future__ import annotations

import os
from pathlib import Path
from typing import List, Optional

try:
    from fastapi import FastAPI, HTTPException
    from pydantic import BaseModel, Field
except ImportError as exc:  # pragma: no cover - optional dep
    raise RuntimeError("pip install 'minimal-rag-project[api]' to use the FastAPI service") from exc

from .config import RagConfig
from .pipeline import RagPipeline
from .store import KnowledgeBase

INDEX_PATH = Path(os.getenv("RAG_INDEX_PATH", "storage/index"))

app = FastAPI(title="Hybrid RAG API", version="0.2.0", description="BM25 + dense + RRF retrieval with citation-grounded answers.")

_pipeline: Optional[RagPipeline] = None


def get_pipeline() -> RagPipeline:
    global _pipeline
    if _pipeline is None:
        if not (INDEX_PATH / "meta.json").exists():
            raise HTTPException(status_code=503, detail=f"index not found at {INDEX_PATH}; POST /ingest first")
        _pipeline = RagPipeline.load(INDEX_PATH)
    return _pipeline


class QueryRequest(BaseModel):
    question: str = Field(..., min_length=1)
    top_k: Optional[int] = None
    rerank: Optional[bool] = None
    multi_query: Optional[bool] = None
    generate: bool = True


class Context(BaseModel):
    score: float
    text: str
    source: str
    chunk_id: str


class QueryResponse(BaseModel):
    question: str
    answer: str
    contexts: List[Context]
    trace: dict


class IngestRequest(BaseModel):
    docs_dir: str = "data/docs"
    index_path: Optional[str] = None


@app.get("/health")
def health():
    return {"status": "ok", "index_present": (INDEX_PATH / "meta.json").exists(), "index_path": str(INDEX_PATH)}


@app.post("/query", response_model=QueryResponse)
def query(req: QueryRequest):
    base = get_pipeline()
    # apply per-request overrides without mutating the shared pipeline config
    overrides = {k: v for k, v in {"top_k": req.top_k, "rerank": req.rerank, "multi_query": req.multi_query}.items() if v is not None}
    if overrides:
        cfg = RagConfig.from_dict({**base.config.to_dict(), **overrides})
        pipeline = RagPipeline(base.kb, cfg)
    else:
        pipeline = base
    response = pipeline.query(req.question, generate=req.generate)
    return response.to_dict()


@app.post("/ingest")
def ingest(req: IngestRequest):
    global _pipeline
    index_path = Path(req.index_path) if req.index_path else INDEX_PATH
    kb = KnowledgeBase.build(Path(req.docs_dir), RagConfig())
    kb.save(index_path)
    if index_path == INDEX_PATH:
        _pipeline = None  # force reload on next query
    return {"indexed_chunks": len(kb.chunks), "embedder": kb.embedder.name, "index_path": str(index_path)}


@app.get("/stats")
def stats():
    return get_pipeline().cache.stats()
