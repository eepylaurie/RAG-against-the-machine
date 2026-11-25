"""Represent a text chunk and its location within a source file."""

from dataclasses import dataclass

from src.chunking.common import Span


@dataclass(frozen=True)
class Chunk:
    """Store a text chunk with its source file path and character offsets.

    Attributes:
        file_path: Path to the source file.
        start: Starting character index of the chunk.
        end: Ending character index of the chunk (exclusive).
        text: Text content of the chunk.
        search_context: Additional context used for search.
    """

    file_path: str
    start: int
    end: int
    text: str
    search_context: str = ""

    def __post_init__(self) -> None:
        """Validate the chunk's offsets and text length.

        Raises:
            ValueError: If the offsets are invalid or the text length does
                not match the span.
        """
        if self.start < 0:
            raise ValueError(f"start must not be negative, got {self.start}")
        if self.end <= self.start:
            raise ValueError(
                f"end ({self.end}) must be greater than start ({self.start})"
            )
        if len(self.text) != self.end - self.start:
            raise ValueError(
                f"text has {len(self.text)} characters but the span "
                f"({self.start}, {self.end}) has {self.end - self.start}"
            )

    @classmethod
    def from_span(cls, file_path: str, text: str, span: Span) -> "Chunk":
        """Create a chunk from a source text and its character span.

        Args:
            file_path: Path to the source file.
            text: Complete source text.
            span: Start and end character indices of the chunk.

        Returns:
            A Chunk containing the text within the specified span.

        Raises:
            ValueError: If the span is empty, invalid, or outside the text.
        """
        start, end = span
        if not 0 <= start < end <= len(text):
            raise ValueError(
                f"Span {span} must satisfy 0 <= start < end <= "
                f"{len(text)} (the length of the text)"
            )
        return cls(
            file_path=file_path, start=start, end=end, text=text[start:end]
        )
