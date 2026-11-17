"""Provide shared types and helpers for splitting and packing text spans."""

import re
from typing import TypeAlias

Span: TypeAlias = tuple[int, int]

_LINE_BREAK = re.compile(r"\r\n|\r|\n")


def validate_max_chunk_size(max_chunk_size: int) -> None:
    """Validate that the maximum chunk size is positive.

    Args:
        max_chunk_size: Maximum allowed number of characters per chunk.

    Raises:
        ValueError: If the maximum chunk size is less than 1.
    """
    if max_chunk_size < 1:
        raise ValueError(
            f"max_chunk_size must be at least 1, got {max_chunk_size}"
        )


def _validate_span_in_text(span: Span, text_length: int) -> None:
    """Validate that a span lies within the text boundaries.

    Args:
        span: Start and end character indices.
        text_length: Total length of the text.

    Raises:
        ValueError: If the span is outside the text boundaries.
    """
    start, end = span
    if not 0 <= start <= end <= text_length:
        raise ValueError(
            f"Span {span} is outside the text (length {text_length})"
        )


def line_start_offsets(text: str) -> list[int]:
    """Return the character offsets at which lines begin.

    Recognizes LF, CRLF, and CR line endings. The returned offsets include
    the text length as a final boundary when necessary.

    Args:
        text: Source text to inspect.

    Returns:
        A list of character offsets marking the beginning of each line
        and the final text boundary."""
    offsets = [0]
    for match in _LINE_BREAK.finditer(text):
        offsets.append(match.end())
    if offsets[-1] != len(text):
        offsets.append(len(text))
    return offsets


def hard_split(span: Span, max_chunk_size: int) -> list[Span]:
    """Split a span into consecutive pieces of at most the given size.

    Args:
        span: Start and end character indices to split.
        max_chunk_size: Maximum allowed length of each piece.

    Returns:
        A list of consecutive, non-overlapping spans.

    Raises:
        ValueError: If the maximum chunk size is invalid or the span
            has a negative start or an end before its start.
    """
    validate_max_chunk_size(max_chunk_size)
    start, end = span
    if start < 0 or start > end:
        raise ValueError(f"Invalid span {span}")
    return [
        (cut, min(cut + max_chunk_size, end))
        for cut in range(start, end, max_chunk_size)
    ]


def merge_spans(pieces: list[Span], max_chunk_size: int) -> list[Span]:
    """Merge adjacent spans without exceeding the maximum chunk size.

    Pieces must be ordered, non-overlapping, non-empty, and no longer
    than the maximum chunk size. Spans separated by gaps remain separate.

    Args:
        pieces: Ordered spans to merge.
        max_chunk_size: Maximum allowed length of a merged span.

    Returns:
        A list of merged spans.

    Raises:
        ValueError: If the maximum chunk size is invalid or a piece is
            empty, invalid, oversized, overlapping, or out of order.
    """
    validate_max_chunk_size(max_chunk_size)
    merged: list[Span] = []
    previous_end = 0
    for start, end in pieces:
        if start < 0 or end <= start:
            raise ValueError(f"Piece {(start, end)} is empty or invalid")
        if end - start > max_chunk_size:
            raise ValueError(
                f"Piece {(start, end)} is longer than {max_chunk_size}"
            )
        if start < previous_end:
            raise ValueError(
                f"Piece {(start, end)} overlaps or is out of order"
            )
        previous_end = end
        if merged and merged[-1][1] == start:
            first_start = merged[-1][0]
            if end - first_start <= max_chunk_size:
                merged[-1] = (first_start, end)
                continue
        merged.append((start, end))
    return merged


def _line_pieces(text: str, span: Span) -> list[Span]:
    """Divide a span into pieces at line-ending boundaries.

    Args:
        text: Complete source text.
        span: Start and end character indices to divide.

    Returns:
        A list of spans, each containing one line or the remaining
        text without a trailing line break.
    """
    start, end = span
    lines: list[Span] = []
    line_start = start
    for match in _LINE_BREAK.finditer(text, start, end):
        lines.append((line_start, match.end()))
        line_start = match.end()
    if line_start < end:
        lines.append((line_start, end))
    return lines


def _paragraph_pieces(text: str, span: Span) -> list[Span]:
    """Divide a span into paragraphs separated by blank lines.

    Args:
        text: Complete source text.
        span: Start and end character indices to divide.

    Returns:
        A list of paragraph spans, preserving their original offsets.
    """
    start, end = span
    paragraphs: list[Span] = []
    paragraph_start = start
    seen_text = False
    after_blank_line = False
    for line_start, line_end in _line_pieces(text, span):
        is_blank = text[line_start:line_end].isspace()
        if not is_blank:
            if after_blank_line:
                paragraphs.append((paragraph_start, line_start))
                paragraph_start = line_start
            seen_text = True
            after_blank_line = False
        elif seen_text:
            after_blank_line = True
    if paragraph_start < end:
        paragraphs.append((paragraph_start, end))
    return paragraphs


def _split_lines_then_characters(
    text: str, span: Span, max_chunk_size: int
) -> list[Span]:
    """Split oversized lines into character-based pieces.

    Lines that fit within the maximum size remain intact. Only lines
    exceeding the limit are split at character boundaries.

    Args:
        text: Complete source text.
        span: Start and end character indices to split.
        max_chunk_size: Maximum allowed length of each piece.

    Returns:
        A list of spans no longer than the maximum chunk size.
    """
    pieces: list[Span] = []
    for line in _line_pieces(text, span):
        if line[1] - line[0] <= max_chunk_size:
            pieces.append(line)
        else:
            pieces.extend(hard_split(line, max_chunk_size))
    return pieces


def split_oversized(text: str, span: Span, max_chunk_size: int) -> list[Span]:
    """Split an oversized span while preserving paragraph and line boundaries.

    Paragraphs are kept intact when possible. Oversized paragraphs are
    split at line boundaries, with character-based splitting as a fallback.

    Args:
        text: Complete source text.
        span: Start and end character indices to split.
        max_chunk_size: Maximum allowed length of each resulting piece.

    Returns:
        A list of spans that do not exceed the maximum chunk size.

    Raises:
        ValueError: If the maximum chunk size is invalid or the span
            lies outside the text boundaries.
    """
    validate_max_chunk_size(max_chunk_size)
    _validate_span_in_text(span, len(text))
    start, end = span
    if start == end:
        return []
    if end - start <= max_chunk_size:
        return [span]
    pieces: list[Span] = []
    for paragraph in _paragraph_pieces(text, span):
        if paragraph[1] - paragraph[0] <= max_chunk_size:
            pieces.append(paragraph)
        else:
            pieces.extend(
                _split_lines_then_characters(text, paragraph, max_chunk_size)
            )
    return pieces


def drop_blank_spans(text: str, spans: list[Span]) -> list[Span]:
    """Remove spans that contain only whitespace.

    Args:
        text: Complete source text.
        spans: Spans to filter.

    Returns:
        The original spans that contain non-whitespace characters.

    Raises:
        ValueError: If any span lies outside the text boundaries.
    """
    kept: list[Span] = []
    for span in spans:
        _validate_span_in_text(span, len(text))
        start, end = span
        if start < end and not text[start:end].isspace():
            kept.append(span)
    return kept


def pack_spans(
    text: str, pieces: list[Span], max_chunk_size: int
) -> list[Span]:
    """Split, merge, and filter spans into valid chunks.

    Oversized pieces are split, adjacent pieces are merged when possible,
    and whitespace-only spans are removed. Gaps between pieces are preserved.

    Args:
        text: Complete source text.
        pieces: Ordered, non-overlapping spans to pack.
        max_chunk_size: Maximum allowed length of each resulting span.

    Returns:
        A list of valid, non-empty spans within the maximum chunk size.

    Raises:
        ValueError: If the maximum chunk size is invalid or the pieces
            overlap, are out of order, or lie outside the text boundaries.
    """
    validate_max_chunk_size(max_chunk_size)
    small_pieces: list[Span] = []
    previous_end = 0
    for piece in pieces:
        _validate_span_in_text(piece, len(text))
        if piece[0] < previous_end:
            raise ValueError(f"Piece {piece} overlaps or is out of order")
        previous_end = piece[1]
        small_pieces.extend(split_oversized(text, piece, max_chunk_size))
    merged = merge_spans(small_pieces, max_chunk_size)
    return drop_blank_spans(text, merged)
