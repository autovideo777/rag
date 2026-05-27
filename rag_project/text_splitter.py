from dataclasses import dataclass
from pathlib import Path
from typing import Iterable, List


@dataclass
class Chunk:
    id: str
    text: str
    source: str
    start: int
    end: int


def split_text(text: str, source: str, chunk_size: int = 800, overlap: int = 120) -> List[Chunk]:
    if chunk_size <= 0:
        raise ValueError("chunk_size must be positive")
    if overlap < 0 or overlap >= chunk_size:
        raise ValueError("overlap must satisfy 0 <= overlap < chunk_size")

    chunks: List[Chunk] = []
    start = 0
    idx = 0
    text = text.strip()

    while start < len(text):
        end = min(start + chunk_size, len(text))
        window = text[start:end]

        if end < len(text):
            split_at = max(window.rfind("\n\n"), window.rfind("\n"), window.rfind("。"), window.rfind("."))
            if split_at > chunk_size * 0.45:
                end = start + split_at + 1
                window = text[start:end]

        chunk_text = window.strip()
        if chunk_text:
            chunks.append(
                Chunk(
                    id=f"{source}#{idx}",
                    text=chunk_text,
                    source=source,
                    start=start,
                    end=end,
                )
            )
            idx += 1

        if end >= len(text):
            break
        start = max(0, end - overlap)

    return chunks


def iter_text_files(root: Path) -> Iterable[Path]:
    for path in sorted(root.rglob("*")):
        if path.is_file() and path.suffix.lower() in {".txt", ".md"}:
            yield path


def load_chunks(root: Path, chunk_size: int = 800, overlap: int = 120) -> List[Chunk]:
    chunks: List[Chunk] = []
    for path in iter_text_files(root):
        text = path.read_text(encoding="utf-8")
        source = str(path.relative_to(root))
        chunks.extend(split_text(text, source=source, chunk_size=chunk_size, overlap=overlap))
    return chunks

