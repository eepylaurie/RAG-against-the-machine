import re
from typing import TypeAlias

Span: TypeAlias = tuple[int, int]

_LINE_BREAK = re.compile(r"\r\n|\r|\n")


def validate_max_chunk_size(max_chunk_size: int) -> None:
    if max_chunk_size < 1:
        raise ValueError(
            f"max_chunk_size must be at least 1, got {max_chunk_size}"
        )


def _validate_span_in_text(span: Span, text_length: int) -> None:
    start, end = span
    if not 0 <= start <= end <= text_length:
        raise ValueError(
            f"Span {span} is outside the text (length {text_length})"
        )


def line_start_offsets(text: str) -> list[int]:
    offsets = [0]
    for match in _LINE_BREAK.finditer(text):
        offsets.append(match.end())
    if offsets[-1] != len(text):
        offsets.append(len(text))
    return offsets


def hard_split(span: Span, max_chunk_size: int) -> list[Span]:
    validate_max_chunk_size(max_chunk_size)
    start, end = span
    if start < 0 or start > end:
        raise ValueError(f"Invalid span {span}")
    return [
        (cut, min(cut + max_chunk_size, end))
        for cut in range(start, end, max_chunk_size)
    ]


def merge_spans(pieces: list[Span], max_chunk_size: int) -> list[Span]:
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
    pieces: list[Span] = []
    for line in _line_pieces(text, span):
        if line[1] - line[0] <= max_chunk_size:
            pieces.append(line)
        else:
            pieces.extend(hard_split(line, max_chunk_size))
    return pieces


def split_oversized(text: str, span: Span, max_chunk_size: int) -> list[Span]:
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
