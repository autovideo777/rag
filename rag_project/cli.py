import argparse
from pathlib import Path

from .rag import answer, build_index, retrieve


def main() -> None:
    parser = argparse.ArgumentParser(description="A small RAG project CLI.")
    subparsers = parser.add_subparsers(dest="command", required=True)

    ingest = subparsers.add_parser("ingest", help="Build a local retrieval index from .txt/.md files.")
    ingest.add_argument("--docs", default="data/docs", help="Directory containing .txt/.md documents.")
    ingest.add_argument("--index", default="storage/index.json", help="Output index path.")
    ingest.add_argument("--chunk-size", type=int, default=800)
    ingest.add_argument("--overlap", type=int, default=120)

    ask = subparsers.add_parser("ask", help="Ask a question against the built index.")
    ask.add_argument("question")
    ask.add_argument("--index", default="storage/index.json")
    ask.add_argument("--top-k", type=int, default=4)
    ask.add_argument("--show-context", action="store_true")

    args = parser.parse_args()

    if args.command == "ingest":
        count = build_index(
            docs_dir=Path(args.docs),
            index_path=Path(args.index),
            chunk_size=args.chunk_size,
            overlap=args.overlap,
        )
        print(f"indexed_chunks={count}")
        return

    if args.command == "ask":
        if args.show_context:
            results = retrieve(Path(args.index), args.question, top_k=args.top_k)
            for rank, (score, chunk) in enumerate(results, start=1):
                print(f"[{rank}] score={score:.4f} source={chunk.source}")
                print(chunk.text)
                print()
            return

        print(answer(Path(args.index), args.question, top_k=args.top_k))


if __name__ == "__main__":
    main()

