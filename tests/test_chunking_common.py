"""Tests for src.chunking.common."""

import random

import pytest

from src.chunking.common import (
    Span,
    drop_blank_spans,
    hard_split,
    line_start_offsets,
    merge_spans,
    pack_spans,
    split_oversized,
    validate_max_chunk_size,
)
from tests.helpers import assert_valid_spans

SIZES = [1, 2, 3, 5, 10, 50, 2000]


def test_checker_accepts_valid_spans_with_whitespace_gap() -> None:
    assert_valid_spans("abc def", [(0, 3), (4, 7)], 3)


def test_checker_accepts_no_spans_for_blank_text() -> None:
    assert_valid_spans("", [], 5)
    assert_valid_spans("  \n\t", [], 5)


@pytest.mark.parametrize(
    ("text", "spans", "max_size"),
    [
        ("abcdef", [(0, 6)], 3),
        ("abcdef", [(0, 4), (3, 6)], 10),
        ("abcdef", [(3, 6), (0, 3)], 10),
        ("abc", [(0, 5)], 10),
        ("abc", [(1, 1)], 10),
        ("a   b", [(0, 1), (1, 4), (4, 5)], 10),
        ("abc def", [(0, 3)], 10),
        ("abc", [], 10),
    ],
)
def test_checker_rejects_violations(
    text: str, spans: list[Span], max_size: int
) -> None:
    with pytest.raises(AssertionError):
        assert_valid_spans(text, spans, max_size)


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


def test_split_oversized_returns_fitting_span_unchanged() -> None:
    assert split_oversized("hello", (0, 5), 10) == [(0, 5)]


def test_split_oversized_empty_span() -> None:
    assert split_oversized("hello", (2, 2), 3) == []


def test_split_oversized_cuts_at_blank_lines() -> None:
    text = "aaaa\n\nbbbb\n\n\ncccc\n"
    assert split_oversized(text, (0, 18), 7) == [(0, 6), (6, 13), (13, 18)]


def test_split_oversized_leading_blank_lines_join_first_paragraph() -> None:
    text = "\n\naaaa\n\nbbbb\n"
    assert split_oversized(text, (0, 13), 8) == [(0, 8), (8, 13)]


def test_split_oversized_falls_back_to_lines() -> None:
    text = "aaa\nbbb\nccc\n"
    assert split_oversized(text, (0, 12), 5) == [(0, 4), (4, 8), (8, 12)]


def test_split_oversized_falls_back_to_character() -> None:
    assert split_oversized("x" * 10, (0, 10), 4) == [(0, 4), (4, 8), (8, 10)]


def test_split_oversized_uses_every_level() -> None:
    text = "ab\n\nxxxxxxx\ncd\n"
    assert split_oversized(text, (0, 15), 5) == [
        (0, 4),
        (4, 9),
        (9, 12),
        (12, 15),
    ]


def test_split_oversized_crlf() -> None:
    text = "aaa\r\n\r\nbbb\r\n"
    assert split_oversized(text, (0, 12), 8) == [(0, 7), (7, 12)]


def test_split_oversized_non_ascii() -> None:
    text = "\u00e9\u00e9\n\n\u00e8\u00e8\n"
    assert split_oversized(text, (0, 7), 4) == [(0, 4), (4, 7)]


def test_split_oversized_only_touches_its_span() -> None:
    text = "XXXXXXXX\n\naaaa\n\nbbbb\n\nYYYYYYYY"
    assert split_oversized(text, (10, 22), 7) == [(10, 16), (16, 22)]


def test_split_oversized_rejects_span_outside_text() -> None:
    with pytest.raises(ValueError):
        split_oversized("abc", (0, 9), 2)


def test_drop_blank_spans_removes_only_blank_spans() -> None:
    assert drop_blank_spans("ab  cd", [(0, 2), (2, 4), (4, 6)]) == [
        (0, 2),
        (4, 6),
    ]


def test_drop_blank_spans_keeps_edge_whitespace() -> None:
    assert drop_blank_spans(" ab ", [(0, 4)]) == [(0, 4)]


def test_drop_blank_spans_unicode_whitespace_and_empty_spans() -> None:
    text = "\u00a0\u2003ab"
    assert drop_blank_spans(text, [(0, 2), (2, 2), (2, 4)]) == [(2, 4)]


def test_drop_blank_spans_no_spans() -> None:
    assert drop_blank_spans("abc", []) == []


def test_drop_blank_spans_rejects_span_outside_text() -> None:
    with pytest.raises(ValueError):
        drop_blank_spans("abc", [(0, 9)])


def test_pack_spans_merges_small_pieces() -> None:
    text = "aa\nbb\ncc\n"
    assert pack_spans(text, [(0, 3), (3, 6), (6, 9)], 6) == [(0, 6), (6, 9)]


def test_pack_spans_splits_then_merges() -> None:
    text = "aaa\nbbb\nccc\nddd\n"
    assert pack_spans(text, [(0, 16)], 8) == [(0, 8), (8, 16)]


def test_pack_spans_drops_whitespace_only_spans() -> None:
    text = "aaa\n   \n\n\n"
    result = pack_spans(text, [(0, 4), (4, 10)], 4)
    assert result == [(0, 4)]
    assert_valid_spans(text, result, 4)


def test_pack_spans_does_not_merge_across_dropped_blank_span() -> None:
    text = "aaa   bbb"
    result = pack_spans(text, [(0, 3), (3, 6), (6, 9)], 4)
    assert result == [(0, 3), (6, 9)]


def test_pack_spans_never_merges_across_a_gap() -> None:
    text = "AAAA XXXX BBBB"
    assert pack_spans(text, [(0, 4), (10, 14)], 100) == [(0, 4), (10, 14)]


def test_pack_spans_long_whitespace_run_leaves_a_gap() -> None:
    text = "aaaa" + " " * 10 + "bbbb"
    result = pack_spans(text, [(0, 4), (4, 14), (14, 18)], 4)
    assert result == [(0, 4), (14, 18)]
    assert_valid_spans(text, result, 4)


def test_pack_spans_empty_inputs() -> None:
    assert pack_spans("", [], 5) == []
    assert pack_spans("abc", [], 5) == []
    assert pack_spans("  \n ", [(0, 4)], 2) == []


def test_pack_spans_skips_empty_pieces() -> None:
    assert pack_spans("abc", [(0, 3), (3, 3)], 5) == [(0, 3)]


def test_pack_spans_validates_input() -> None:
    with pytest.raises(ValueError, match="max_chunk_size"):
        pack_spans("abc", [(0, 3)], 0)
    with pytest.raises(ValueError):
        pack_spans("abc", [(0, 9)], 5)
    with pytest.raises(ValueError):
        pack_spans("abcdef", [(0, 4), (3, 6)], 10)


SWEEP_TEXTS = [
    "",
    "   \n\n  \t ",
    "single line, no newline",
    "line one\nline two\n\nparagraph two\n",
    "windows\r\nline\r\n\r\nendings\r\n",
    "old mac\rline\r\rendings\r",
    "caf\u00e9 \u00e8\u00e8\n\n"
    "\u65e5\u672c\u8a9e\u306e\u30c6\u30ad\u30b9\u30c8\n",
    "x" * 300,
    "word " * 100,
    "a\n" + "\n" * 40 + "b\n",
    "form\x0cfeed and \u2028 separator \x85 text\n\nnext\n",
]


@pytest.mark.parametrize("text", SWEEP_TEXTS)
@pytest.mark.parametrize("size", SIZES)
def test_pack_spans_sweep_whole_text(text: str, size: int) -> None:
    pieces = [(0, len(text))] if text else []
    assert_valid_spans(text, pack_spans(text, pieces, size), size)


@pytest.mark.parametrize("text", SWEEP_TEXTS)
@pytest.mark.parametrize("size", SIZES)
def test_pack_spans_sweep_line_pieces(text: str, size: int) -> None:
    offsets = line_start_offsets(text)
    pieces = list(zip(offsets, offsets[1:]))
    assert_valid_spans(text, pack_spans(text, pieces, size), size)


def _random_text(rng: random.Random) -> str:
    alphabet = ["a", "b", " ", "\t", "\n", "\r", "\u00e9", "\x0c"]
    return "".join(rng.choice(alphabet) for _ in range(rng.randint(0, 80)))


def test_pack_spans_random_texts() -> None:
    rng = random.Random(12345)
    for _ in range(300):
        text = _random_text(rng)
        size = rng.choice([1, 2, 3, 7, 20])
        count = min(4, len(text) + 1)
        cuts = sorted(rng.sample(range(len(text) + 1), count))
        edges = [0, *cuts, len(text)]
        pieces = [(a, b) for a, b in zip(edges, edges[1:]) if a < b]
        assert_valid_spans(text, pack_spans(text, pieces, size), size)


def test_pack_spans_random_pieces_with_gaps() -> None:
    rng = random.Random(7)
    for _ in range(300):
        text = _random_text(rng)
        size = rng.choice([1, 2, 3, 7, 20])
        pieces: list[Span] = []
        position = rng.randint(0, 3)
        while position < len(text):
            end = min(len(text), position + rng.randint(1, 15))
            pieces.append((position, end))
            position = end + rng.randint(0, 3)
        result = pack_spans(text, pieces, size)
        inside_pieces = {i for a, b in pieces for i in range(a, b)}
        inside_result = {i for a, b in result for i in range(a, b)}
        assert inside_result <= inside_pieces
        previous_end = 0
        for start, end in result:
            assert start >= previous_end and end - start <= size
            assert not text[start:end].isspace()
            previous_end = end
        for i in inside_pieces - inside_result:
            assert text[i].isspace()
