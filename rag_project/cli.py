"""Command-line interface.

    rag-demo ingest  --docs data/docs --index storage/index
    rag-demo ask     "How does RRF work?" --rerank --multi-query
    rag-demo eval    --qa data/eval/qa.jsonl --k 3
    rag-demo config

The CLI is a thin shell over RagConfig + RagPipeline so every retrieval/
generation knob is reachable from the terminal.
"""

from __future__ import annotations

import argparse
import json
from pathlib import Path

from .config import RagConfig
from .eval.harness import evaluate, format_summary
from .pipeline import RagPipeline
from .store import KnowledgeBase


def _config_from_args(args) -> RagConfig:
    cfg = RagConfig()
    for field_name in (
        "chunk_size", "chunk_overlap", "embedding_backend", "top_k", "candidate_k",
        "dense_weight", "rerank", "rerank_backend", "multi_query", "llm_backend",
    ):
        val = getattr(args, field_name, None)
        if val is not None:
            setattr(cfg, field_name, val)
    return cfg


def _add_retrieval_flags(p: argparse.ArgumentParser) -> None:
    p.add_argument("--top-k", dest="top_k", type=int)
    p.add_argument("--candidate-k", dest="candidate_k", type=int)
    p.add_argument("--dense-weight", dest="dense_weight", type=float)
    p.add_argument("--rerank", action="store_true", default=None)
    p.add_argument("--rerank-backend", dest="rerank_backend", choices=["heuristic", "cross-encoder", "llm"])
    p.add_argument("--multi-query", dest="multi_query", action="store_true", default=None)
    p.add_argument("--llm-backend", dest="llm_backend", choices=["auto", "anthropic", "openai", "none"])


def build_parser() -> argparse.ArgumentParser:
    parser = argparse.ArgumentParser(prog="rag-demo", description="Hybrid RAG toolkit CLI.")
    sub = parser.add_subparsers(dest="command", required=True)

    ingest = sub.add_parser("ingest", help="Build a hybrid index from .md/.txt docs.")
    ingest.add_argument("--docs", default="data/docs")
    ingest.add_argument("--index", default="storage/index")
    ingest.add_argument("--chunk-size", dest="chunk_size", type=int)
    ingest.add_argument("--chunk-overlap", dest="chunk_overlap", type=int)
    ingest.add_argument("--embedding-backend", dest="embedding_backend",
                        choices=["hashing", "openai", "sentence-transformers"])

    ask = sub.add_parser("ask", help="Ask a question against the index.")
    ask.add_argument("question")
    ask.add_argument("--index", default="storage/index")
    ask.add_argument("--no-generate", dest="generate", action="store_false", default=True)
    ask.add_argument("--show-context", action="store_true")
    ask.add_argument("--json", action="store_true", help="Emit the full response as JSON.")
    _add_retrieval_flags(ask)

    ev = sub.add_parser("eval", help="Evaluate retrieval/answer quality over a QA set.")
    ev.add_argument("--index", default="storage/index")
    ev.add_argument("--qa", default="data/eval/qa.jsonl")
    ev.add_argument("--k", type=int, default=5)
    ev.add_argument("--generate", action="store_true", help="Also score answers (needs an LLM).")
    ev.add_argument("--json", action="store_true")
    _add_retrieval_flags(ev)

    cfg = sub.add_parser("config", help="Print the resolved configuration.")
    _add_retrieval_flags(cfg)

    return parser


def main(argv=None) -> None:
    args = build_parser().parse_args(argv)

    if args.command == "ingest":
        cfg = _config_from_args(args)
        kb = KnowledgeBase.build(Path(args.docs), cfg)
        kb.save(Path(args.index))
        print(f"indexed_chunks={len(kb.chunks)} embedder={kb.embedder.name} index={args.index}")
        return

    if args.command == "ask":
        cfg = _config_from_args(args)
        pipeline = RagPipeline.load(Path(args.index), cfg)
        response = pipeline.query(args.question, generate=args.generate)
        if args.json:
            print(json.dumps(response.to_dict(), ensure_ascii=False, indent=2))
            return
        if args.generate:
            print(response.answer)
            print()
        if args.show_context or not args.generate:
            print("--- retrieved context ---")
            for i, c in enumerate(response.contexts, 1):
                print(f"[{i}] score={c.score} source={c.source}")
                print(c.text)
                print()
        print(f"(trace: {response.trace.get('timing_ms')} cache={response.trace.get('cache')})")
        return

    if args.command == "eval":
        cfg = _config_from_args(args)
        result = evaluate(Path(args.index), Path(args.qa), cfg, k=args.k, generate=args.generate)
        if args.json:
            print(json.dumps(result, ensure_ascii=False, indent=2))
        else:
            print(format_summary(result))
        return

    if args.command == "config":
        print(json.dumps(_config_from_args(args).to_dict(), ensure_ascii=False, indent=2))
        return


if __name__ == "__main__":
    main()
