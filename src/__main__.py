"""Command-line interface for the RAG application."""

import json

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


def search(
    query: str,
    k: int = 5,
    index_path: str = "data/processed/bm25_index.json",
) -> None:
    """Search the index and display the most relevant source chunks."""
    if not query.strip():
        print("Error: query cannot be empty.")
        return

    if k <= 0:
        print("Error: k must be greater than 0.")
        return

    try:
        bm25_index = BM25Index.load(index_path)
    except FileNotFoundError:
        print(
            f"Error: index not found at '{index_path}'. "
            f"Run the index command first."
        )
        return
    except (json.JSONDecodeError, KeyError, TypeError, ValueError):
        print(f"Error: could not load a valid index from '{index_path}'.")
        return

    results = bm25_index.search(query, k)

    if not results:
        print("No relevant sources found.")
        return

    for rank, chunk in enumerate(results, start=1):
        print(f"\n{rank}. {chunk.file_path} [{chunk.start}:{chunk.end}]")
        print(chunk.text)


def main() -> None:
    """Run the command-line interface."""
    fire.Fire({"index": index, "search": search})


if __name__ == "__main__":
    main()
