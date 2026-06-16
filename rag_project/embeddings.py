"""Pluggable embedding backends behind a single `Embedder` interface.

The default `HashingEmbedder` needs nothing but numpy, so the project runs
fully offline out of the box. Swap in `openai` or `sentence-transformers`
via config to get genuine semantic vectors -- the rest of the pipeline is
unchanged because every backend returns L2-normalised float32 vectors.
"""

from __future__ import annotations

import hashlib
import json
import os
import urllib.error
import urllib.request
from typing import List, Protocol

import numpy as np

from .text import tokenize


def _stable_hash(token: str) -> int:
    """Deterministic across processes (unlike the salted built-in ``hash``).

    Built-in ``hash`` of a string is randomised by ``PYTHONHASHSEED``, which
    would make doc vectors (built in one process) and query vectors (computed
    in another) use different buckets — silently breaking the dense channel.
    """
    return int.from_bytes(hashlib.blake2b(token.encode("utf-8"), digest_size=8).digest(), "little")


class Embedder(Protocol):
    name: str
    dim: int

    def embed(self, texts: List[str]) -> np.ndarray:  # -> (n, dim) float32, L2-normalised
        ...


def _l2_normalise(matrix: np.ndarray) -> np.ndarray:
    norms = np.linalg.norm(matrix, axis=1, keepdims=True)
    norms[norms == 0] = 1.0
    return (matrix / norms).astype(np.float32)


class HashingEmbedder:
    """Deterministic, dependency-free dense embedder (the feature-hashing trick).

    Tokens are hashed into a fixed-dimensional space with a signed hash and
    sub-linear term frequency. It is lexical rather than semantic, but it gives
    a real dense vector channel for the hybrid retriever and runs anywhere with
    zero downloads -- ideal as a default and for CI.
    """

    name = "hashing"

    def __init__(self, dim: int = 1024):
        self.dim = dim

    def _embed_one(self, text: str) -> np.ndarray:
        vec = np.zeros(self.dim, dtype=np.float32)
        for token in tokenize(text):
            h = _stable_hash(token)
            idx = h % self.dim
            sign = 1.0 if (h >> 17) & 1 else -1.0
            vec[idx] += sign
        # sub-linear scaling damps very frequent tokens
        nz = vec != 0
        vec[nz] = np.sign(vec[nz]) * (1.0 + np.log(np.abs(vec[nz])))
        return vec

    def embed(self, texts: List[str]) -> np.ndarray:
        if not texts:
            return np.zeros((0, self.dim), dtype=np.float32)
        matrix = np.vstack([self._embed_one(t) for t in texts])
        return _l2_normalise(matrix)


class OpenAICompatibleEmbedder:
    """Calls any OpenAI-compatible `/embeddings` endpoint (OpenAI, Azure, local
    vLLM/Ollama, etc.). Uses only the stdlib so there is no SDK dependency."""

    name = "openai"

    def __init__(self, model: str = "text-embedding-3-small", dim: int = 1536):
        self.model = model
        self.dim = dim
        self._api_key = os.getenv("OPENAI_API_KEY")
        self._base_url = os.getenv("OPENAI_BASE_URL", "https://api.openai.com/v1").rstrip("/")
        if not self._api_key:
            raise RuntimeError("OPENAI_API_KEY is required for the 'openai' embedding backend")

    def embed(self, texts: List[str]) -> np.ndarray:
        if not texts:
            return np.zeros((0, self.dim), dtype=np.float32)
        payload = {"model": self.model, "input": texts}
        request = urllib.request.Request(
            f"{self._base_url}/embeddings",
            data=json.dumps(payload).encode("utf-8"),
            headers={"Authorization": f"Bearer {self._api_key}", "Content-Type": "application/json"},
            method="POST",
        )
        with urllib.request.urlopen(request, timeout=60) as response:
            body = json.loads(response.read().decode("utf-8"))
        vectors = [item["embedding"] for item in sorted(body["data"], key=lambda x: x["index"])]
        matrix = np.asarray(vectors, dtype=np.float32)
        self.dim = matrix.shape[1]
        return _l2_normalise(matrix)


class SentenceTransformerEmbedder:
    """Optional local semantic embeddings. Imported lazily so it is only a
    dependency when explicitly selected."""

    name = "sentence-transformers"

    def __init__(self, model: str = "sentence-transformers/all-MiniLM-L6-v2"):
        try:
            from sentence_transformers import SentenceTransformer
        except ImportError as exc:  # pragma: no cover - optional dep
            raise RuntimeError(
                "pip install 'minimal-rag-project[st]' to use the sentence-transformers backend"
            ) from exc
        self._model = SentenceTransformer(model)
        self.dim = self._model.get_sentence_embedding_dimension()

    def embed(self, texts: List[str]) -> np.ndarray:
        if not texts:
            return np.zeros((0, self.dim), dtype=np.float32)
        matrix = np.asarray(self._model.encode(texts), dtype=np.float32)
        return _l2_normalise(matrix)


def get_embedder(backend: str, dim: int = 1024, model: str = "text-embedding-3-small") -> Embedder:
    backend = backend.lower()
    if backend == "hashing":
        return HashingEmbedder(dim=dim)
    if backend == "openai":
        return OpenAICompatibleEmbedder(model=model, dim=dim)
    if backend in {"st", "sentence-transformers"}:
        return SentenceTransformerEmbedder(model=model)
    raise ValueError(f"unknown embedding backend: {backend!r}")
