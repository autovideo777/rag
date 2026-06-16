"""Generation layer: a single `LLMClient` over multiple backends.

- "anthropic" → the official `anthropic` SDK (optional extra), default model
  claude-opus-4-8.
- "openai"    → any OpenAI-compatible /chat/completions endpoint via the stdlib
  (no SDK dependency), so it works with OpenAI, Azure, vLLM, Ollama, etc.
- "none"      → no LLM configured; the pipeline falls back to extractive answers.

"auto" prefers Anthropic if its key + SDK are present, then OpenAI, then none.
All backends are answered with a citation-grounded prompt so answers cite the
retrieved sources by index.
"""

from __future__ import annotations

import json
import os
import urllib.error
import urllib.request
from typing import List, Optional, Tuple

from .text_splitter import Chunk

Candidate = Tuple[float, Chunk]

SYSTEM_PROMPT = (
    "You are a precise RAG assistant. Answer ONLY from the provided context. "
    "Cite the sources you use inline with bracketed indices like [1], [2]. "
    "If the context is insufficient, say so explicitly and state what is missing. "
    "Do not invent facts that are not in the context."
)


def build_context_block(results: List[Candidate]) -> str:
    blocks = []
    for idx, (score, chunk) in enumerate(results, start=1):
        blocks.append(f"[{idx}] (source={chunk.source}, score={score:.3f})\n{chunk.text}")
    return "\n\n".join(blocks)


def build_user_prompt(question: str, results: List[Candidate]) -> str:
    return (
        f"Question: {question}\n\n"
        f"Context:\n{build_context_block(results)}\n\n"
        "Answer the question using only the context above. Cite sources inline as [n], "
        "and list the sources you used at the end."
    )


class LLMClient:
    def __init__(self, backend: str = "auto", model: str = "gpt-4o-mini", temperature: float = 0.2):
        self.temperature = temperature
        self.backend = self._resolve_backend(backend)
        self.model = self._resolve_model(self.backend, model)

    # ---- backend resolution ----
    @staticmethod
    def _has_anthropic() -> bool:
        if not os.getenv("ANTHROPIC_API_KEY"):
            return False
        try:
            import anthropic  # noqa: F401
            return True
        except ImportError:
            return False

    def _resolve_backend(self, backend: str) -> str:
        backend = (backend or "auto").lower()
        if backend != "auto":
            return backend
        if self._has_anthropic():
            return "anthropic"
        if os.getenv("OPENAI_API_KEY"):
            return "openai"
        return "none"

    @staticmethod
    def _resolve_model(backend: str, model: str) -> str:
        # If switching to Anthropic but the configured model is an OpenAI default,
        # use Anthropic's flagship (overridable via RAG_MODEL).
        if backend == "anthropic" and (not model or model.startswith("gpt")):
            return os.getenv("RAG_MODEL", "claude-opus-4-8")
        return model

    @property
    def available(self) -> bool:
        return self.backend in {"anthropic", "openai"}

    # ---- generic completion (used by reranker / query expansion) ----
    def complete(self, prompt: str, system: Optional[str] = None, temperature: Optional[float] = None) -> str:
        temp = self.temperature if temperature is None else temperature
        if self.backend == "anthropic":
            return self._anthropic_complete(prompt, system, temp)
        if self.backend == "openai":
            return self._openai_complete(prompt, system, temp)
        return ""

    # ---- grounded RAG answer ----
    def answer(self, question: str, results: List[Candidate]) -> str:
        if not results:
            return "No relevant context was retrieved, so I cannot answer."
        if not self.available:
            return extractive_answer(question, results)
        return self.complete(build_user_prompt(question, results), system=SYSTEM_PROMPT)

    # ---- backend implementations ----
    def _anthropic_complete(self, prompt: str, system: Optional[str], temperature: float) -> str:
        import anthropic

        client = anthropic.Anthropic()
        try:
            resp = client.messages.create(
                model=self.model,
                max_tokens=2048,
                system=system or "You are a helpful assistant.",
                messages=[{"role": "user", "content": prompt}],
            )
        except anthropic.APIError as exc:  # pragma: no cover - network path
            return f"[anthropic error: {exc}]"
        return "".join(b.text for b in resp.content if b.type == "text").strip()

    def _openai_complete(self, prompt: str, system: Optional[str], temperature: float) -> str:
        api_key = os.getenv("OPENAI_API_KEY")
        base_url = os.getenv("OPENAI_BASE_URL", "https://api.openai.com/v1").rstrip("/")
        payload = {
            "model": self.model,
            "messages": [
                {"role": "system", "content": system or "You are a helpful assistant."},
                {"role": "user", "content": prompt},
            ],
            "temperature": temperature,
        }
        request = urllib.request.Request(
            f"{base_url}/chat/completions",
            data=json.dumps(payload).encode("utf-8"),
            headers={"Authorization": f"Bearer {api_key}", "Content-Type": "application/json"},
            method="POST",
        )
        try:
            with urllib.request.urlopen(request, timeout=60) as response:
                body = json.loads(response.read().decode("utf-8"))
        except urllib.error.URLError as exc:  # pragma: no cover - network path
            return f"[openai error: {exc}]"
        return body["choices"][0]["message"]["content"].strip()


def extractive_answer(question: str, results: List[Candidate]) -> str:
    """No-LLM fallback: return the top contexts with their citation indices."""
    lines = [
        "No LLM is configured (set ANTHROPIC_API_KEY or OPENAI_API_KEY for generated answers).",
        "Most relevant retrieved context:",
        "",
    ]
    for idx, (score, chunk) in enumerate(results, start=1):
        preview = " ".join(chunk.text.split())
        if len(preview) > 320:
            preview = preview[:320] + "..."
        lines.append(f"[{idx}] (score={score:.3f}, source={chunk.source}) {preview}")
    return "\n".join(lines)
