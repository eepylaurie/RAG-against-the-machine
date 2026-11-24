"""Command-line interface for the RAG application."""

import fire

from src.indexing import collect_chunks
from src.search import BM25Index


def index(
    max_chunk_size: int = 2000,
    corpus_path: str = "data/raw",
    index_path: str = "data/processed/bm25_index.json",
) -> None:
    """Build and save the BM25 index from the source corpus."""
    chunks = collect_chunks(corpus_path, max_chunk_size)
    bm25_index = BM25Index(chunks)
    bm25_index.save(index_path)

    print(f"Ingestion complete! Indexed {len(chunks)} chunks.")
    print(f"Index saved to {index_path}")


def main() -> None:
    """Run the command-line interface."""
    fire.Fire({"index": index})


if __name__ == "__main__":
    main()
