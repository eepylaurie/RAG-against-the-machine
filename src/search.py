"""Build, persist and search the BM25 index."""

import json
import re
from pathlib import Path

from rank_bm25 import BM25Okapi

from src.chunking import Chunk


def tokenize(text: str) -> list[str]:
    """Tokenize text while retaining complete identifiers and their parts."""
    tokens: list[str] = []

    for word in re.findall(r"[A-Za-z0-9_]+", text.lower()):
        tokens.append(word)

        if "_" in word:
            tokens.extend(part for part in word.split("_") if part)

    return tokens


def _clean_search_text(text: str) -> str:
    """Remove MkDocs presentation syntax from text used for searching."""
    lines = []

    for line in text.splitlines():
        stripped = line.strip()

        if stripped.startswith("--8<--"):
            continue

        if re.match(r'^===\s+"[^"]+"\s*$', stripped):
            continue

        lines.append(line)

    return "\n".join(lines)


class BM25Index:
    """Search source chunks using BM25."""

    def __init__(self, chunks: list[Chunk], b: float = 0.75) -> None:
        if not chunks:
            raise ValueError("Cannot build an index without chunks")

        self.chunks = chunks
        self._tokenized = [
            tokenize(
                f"{Path(chunk.file_path).stem} "
                f"{_clean_search_text(chunk.text)} "
                f"{chunk.search_context}"
            )
            for chunk in chunks
        ]
        self.b = b
        self._bm25 = BM25Okapi(
            self._tokenized, b=b  # type: ignore[call-arg]
        )

    def search(self, query: str, k: int = 5) -> list[Chunk]:
        """Return the top-k chunks relevant to a query."""
        if k <= 0:
            return []

        query_tokens = tokenize(query)
        if not query_tokens:
            return []

        scores = self._bm25.get_scores(query_tokens)
        ranked = sorted(
            enumerate(scores),
            key=lambda item: item[1],
            reverse=True,
        )

        return [self.chunks[index] for index, score in ranked[:k] if score > 0]

    def save(self, path: str | Path) -> None:
        """Persist chunk metadata and text as JSON."""
        file_path = Path(path)
        file_path.parent.mkdir(parents=True, exist_ok=True)

        data = {
            "b": self.b,
            "chunks": [
                {
                    "file_path": chunk.file_path,
                    "start": chunk.start,
                    "end": chunk.end,
                    "text": chunk.text,
                    "search_context": chunk.search_context,
                }
                for chunk in self.chunks
            ]
        }

        file_path.write_text(
            json.dumps(data, ensure_ascii=False),
            encoding="utf-8",
        )

    @classmethod
    def load(cls, path: str | Path) -> "BM25Index":
        """Load chunks from JSON and rebuild the BM25 index."""
        file_path = Path(path)
        data = json.loads(file_path.read_text(encoding="utf-8"))

        chunks = [Chunk(**item) for item in data["chunks"]]

        return cls(chunks, b=data.get("b", 0.75))
