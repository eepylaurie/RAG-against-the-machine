"""Collect source-code and documentation chunks for indexing."""

from pathlib import Path
from tqdm import tqdm

from src.chunking import Chunk
from src.chunking.markdown_chunker import chunk_markdown
from src.chunking.python_chunker import chunk_python

SUPPORTED_EXTENSIONS = {".py", ".md", ".txt"}


def collect_chunks(
    corpus_path: str | Path,
    max_chunk_size: int,
) -> list[Chunk]:
    """Read supported corpus files and convert their spans into chunks.

    File paths are stored relative to the current working directory so
    they match the paths used in the provided datasets.
    """
    root = Path(corpus_path)
    if not root.is_dir():
        raise FileNotFoundError(f"Corpus directory not found: {root}")

    chunks: list[Chunk] = []

    files = sorted(
        path
        for path in root.rglob("*")
        if path.is_file() and path.suffix.lower() in SUPPORTED_EXTENSIONS
    )

    for path in tqdm(files, desc="Indexing files", unit="file"):
        text = path.read_text(encoding="utf-8")
        relative_path = path.as_posix()

        if path.suffix.lower() == ".py":
            spans = chunk_python(text, max_chunk_size)
        else:
            spans = chunk_markdown(text, max_chunk_size)

        chunks.extend(
            Chunk.from_span(relative_path, text, span) for span in spans
        )

    return chunks
