"""Tests for src.chunking.common."""

import pytest

from src.chunking.common import (
    Span,
    hard_split,
    line_start_offsets,
    merge_spans,
    validate_max_chunk_size,
)


@pytest.mark.parametrize("size", [1, 2, 2000])
def test_validate_accepts_positive_sizes(size: int) -> None:
    validate_max_chunk_size(size)


@pytest.mark.parametrize("size", [0, -1])
def test_validate_rejects_non_positive_sizes(size: int) -> None:
    with pytest.raises(ValueError, match="max_chunk_size"):
        validate_max_chunk_size(size)


@pytest.mark.parametrize(
    ("text", "expected"),
    [
        ("", [0]),
        ("a", [0, 1]),
        ("a\nb", [0, 2, 3]),
        ("a\n", [0, 2]),
        ("\n\n", [0, 1, 2]),
        ("a\r\nb", [0, 3, 4]),
        ("a\rb", [0, 2, 3]),
        ("a\r\nb\rc\n", [0, 3, 5, 7]),
        ("a\nb\n\nc", [0, 2, 4, 5, 6]),
        ("a\x0cb\u2028c\x85d", [0, 7]),
    ],
)
def test_line_start_offsets(text: str, expected: list[int]) -> None:
    assert line_start_offsets(text) == expected


@pytest.mark.parametrize(
    ("span", "size", "expected"),
    [
        ((0, 10), 5, [(0, 5), (5, 10)]),
        ((0, 11), 5, [(0, 5), (5, 10), (10, 11)]),
        ((3, 6), 1, [(3, 4), (4, 5), (5, 6)]),
        ((2, 4), 10, [(2, 4)]),
        ((5, 5), 3, []),
    ],
)
def test_hard_split(span: Span, size: int, expected: list[Span]) -> None:
    assert hard_split(span, size) == expected


def test_hard_split_rejects_bad_input() -> None:
    with pytest.raises(ValueError):
        hard_split((0, 5), 0)
    with pytest.raises(ValueError):
        hard_split((-1, 5), 3)
    with pytest.raises(ValueError):
        hard_split((5, 2), 3)


@pytest.mark.parametrize(
    ("pieces", "size", "expected"),
    [
        ([], 5, []),  # empty input
        ([(0, 3)], 5, [(0, 3)]),  # single piece
        ([(0, 2), (2, 4), (4, 6)], 4, [(0, 4), (4, 6)]),
        ([(0, 2), (2, 4), (4, 6)], 6, [(0, 6)]),
        ([(0, 2), (2, 4)], 4, [(0, 4)]),  # exactly at limit
        ([(0, 2), (2, 5)], 4, [(0, 2), (2, 5)]),  # one character too many
        ([(0, 2), (3, 5)], 10, [(0, 2), (3, 5)]),  # gap between pieces
    ],
)
def test_merge_spans(
    pieces: list[Span], size: int, expected: list[Span]
) -> None:
    assert merge_spans(pieces, size) == expected


@pytest.mark.parametrize(
    "pieces",
    [
        [(0, 9)],  # longer than limit
        [(0, 3), (2, 4)],  # overlap
        [(3, 5), (0, 2)],  # out of order
        [(2, 2)],  # empty piece
    ],
)
def test_merge_spans_rejects_bad_pieces(pieces: list[Span]) -> None:
    with pytest.raises(ValueError):
        merge_spans(pieces, 5)
