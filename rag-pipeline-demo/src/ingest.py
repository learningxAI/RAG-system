"""Load documents from disk and split them into overlapping chunks."""
from dataclasses import dataclass
from pathlib import Path

from src.config import config


@dataclass
class Chunk:
    id: str
    text: str
    source: str
    chunk_index: int


def load_documents(path: str) -> list[tuple[str, str]]:
    """Load all .txt files under `path`. Returns list of (filename, text)."""
    doc_dir = Path(path)
    if not doc_dir.exists():
        raise FileNotFoundError(f"No such path: {path}")

    files = sorted(doc_dir.glob("**/*.txt")) if doc_dir.is_dir() else [doc_dir]
    documents = []
    for f in files:
        text = f.read_text(encoding="utf-8").strip()
        if text:
            documents.append((f.name, text))
    return documents


def chunk_text(
    text: str,
    source: str,
    chunk_size: int = config.chunk_size,
    overlap: int = config.chunk_overlap,
) -> list[Chunk]:
    """Split text into overlapping word-based chunks.

    Word-based (rather than character-based) chunking keeps chunk sizes
    roughly proportional to token count without needing a tokenizer.
    """
    words = text.split()
    if not words:
        return []

    chunks = []
    step = max(chunk_size - overlap, 1)
    idx = 0
    chunk_index = 0
    while idx < len(words):
        window = words[idx : idx + chunk_size]
        chunk_str = " ".join(window)
        chunks.append(
            Chunk(
                id=f"{source}::chunk-{chunk_index}",
                text=chunk_str,
                source=source,
                chunk_index=chunk_index,
            )
        )
        chunk_index += 1
        idx += step

    return chunks


def ingest_path(path: str) -> list[Chunk]:
    """Load documents from `path` and return all chunks across all files."""
    documents = load_documents(path)
    all_chunks: list[Chunk] = []
    for filename, text in documents:
        all_chunks.extend(chunk_text(text, source=filename))
    return all_chunks
