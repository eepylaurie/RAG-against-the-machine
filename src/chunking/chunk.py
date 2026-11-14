"""The Chunk data class."""

from dataclasses import dataclass

from src.chunking.common import Span


@dataclass(frozen=True)
class Chunk:
    file_path: str
    start: int
    end: int
    text: str

    def __post_init__(self) -> None:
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
        start, end = span
        if not 0 <= start < end <= len(text):
            raise ValueError(
                f"Span {span} must satisfy 0 <= start < end <= "
                f"{len(text)} (the length of the text)"
            )
        return cls(
            file_path=file_path, start=start, end=end, text=text[start:end]
        )
