"""Tests for src.chunking.chunk."""

import pytest

import src.chunking as chunking
from src.chunking import Chunk, Span

PATH = "data/raw/vllm-0.10.1/docs/features/lora.md"


def test_valid_chunk() -> None:
    chunk = Chunk(file_path=PATH, start=2, end=5, text="cde")
    assert (chunk.file_path, chunk.start, chunk.end, chunk.text) == (
        PATH,
        2,
        5,
        "cde",
    )


def test_chunk_is_frozen() -> None:
    chunk = Chunk(file_path=PATH, start=0, end=1, text="a")
    with pytest.raises(AttributeError):
        setattr(chunk, "start", 5)


def test_chunk_equality_and_hash() -> None:
    first = Chunk(file_path=PATH, start=0, end=1, text="a")
    second = Chunk(file_path=PATH, start=0, end=1, text="a")
    assert first == second
    assert len({first, second}) == 1


@pytest.mark.parametrize(
    ("start", "end", "text"),
    [
        (-1, 2, "abc"),
        (3, 3, ""),
        (4, 2, "ab"),
        (0, 3, "ab"),
        (0, 2, "abc"),
    ],
)
def test_invalid_chunk_values(start: int, end: int, text: str) -> None:
    with pytest.raises(ValueError):
        Chunk(file_path=PATH, start=start, end=end, text=text)


def test_from_span_takes_the_exact_slice() -> None:
    original = "0123456789"
    chunk = Chunk.from_span(PATH, original, (3, 7))
    assert (chunk.start, chunk.end, chunk.text) == (3, 7, "3456")
    assert chunk.text == original[chunk.start:chunk.end]


def test_from_span_non_ascii_and_crlf() -> None:
    original = "caf\u00e9\r\nna\u00efve\r\n"
    chunk = Chunk.from_span(PATH, original, (3, 7))
    assert chunk.text == "\u00e9\r\nn"
    assert len(chunk.text) == 4


def test_from_span_whole_text() -> None:
    chunk = Chunk.from_span(PATH, "abc", (0, 3))
    assert chunk.text == "abc"


@pytest.mark.parametrize(
    "span",
    [(-1, 3), (0, 4), (2, 2), (3, 1), (5, 9)],
)
def test_from_span_rejects_spans_outside_the_text(span: Span) -> None:
    with pytest.raises(ValueError, match="Span"):
        Chunk.from_span(PATH, "abc", span)


def test_file_path_is_kept_verbatim() -> None:
    chunk = Chunk.from_span(PATH, "abc", (0, 3))
    assert chunk.file_path == PATH


def test_package_exports() -> None:
    assert chunking.Chunk is Chunk
    assert set(chunking.__all__) == {"Chunk", "Span"}
