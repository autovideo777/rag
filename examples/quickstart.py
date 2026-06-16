"""Programmatic quickstart for the hybrid RAG toolkit.

    python examples/quickstart.py

Builds an in-memory index from data/docs, runs a hybrid query, and prints the
cited contexts and per-stage timing. With ANTHROPIC_API_KEY / OPENAI_API_KEY set
it also prints a generated, source-cited answer.
"""

import sys
from pathlib import Path

sys.path.insert(0, str(Path(__file__).resolve().parent.parent))  # run without pip install

from rag_project import KnowledgeBase, RagConfig, RagPipeline

config = RagConfig(rerank=True, rerank_backend="heuristic", multi_query=False)
kb = KnowledgeBase.build(Path("data/docs"), config)
pipeline = RagPipeline(kb, config)

response = pipeline.query("How does Reciprocal Rank Fusion work?", generate=True)

print("Q:", response.question)
print("\nAnswer:\n", response.answer)
print("\nCited contexts:")
for i, ctx in enumerate(response.contexts, 1):
    print(f"  [{i}] {ctx.source}  (score={ctx.score})")
print("\nTrace:", response.trace["timing_ms"])
