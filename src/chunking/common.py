import re
from typing import TypeAlias

Span: TypeAlias = tuple[int, int]

_LINE_BREAK = re.compile(r"\r\n|\r|\n")


def validate_max_chunk_size(max_chunk_size: int) -> None:
    if max_chunk_size < 1:
        raise ValueError(
            f"max_chunk_size must be at least 1, got {max_chunk_size}"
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
