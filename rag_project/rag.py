from pathlib import Path
from typing import List, Tuple

from .index import TfidfIndex
from .llm import call_openai_compatible
from .text_splitter import Chunk, load_chunks


def build_index(docs_dir: Path, index_path: Path, chunk_size: int = 800, overlap: int = 120) -> int:
    chunks = load_chunks(docs_dir, chunk_size=chunk_size, overlap=overlap)
    index = TfidfIndex(chunks)
    index.save(index_path)
    return len(chunks)


def retrieve(index_path: Path, question: str, top_k: int = 4) -> List[Tuple[float, Chunk]]:
    index = TfidfIndex.load(index_path)
    return index.search(question, top_k=top_k)


def answer(index_path: Path, question: str, top_k: int = 4) -> str:
    results = retrieve(index_path, question=question, top_k=top_k)
    return call_openai_compatible(question, results)

