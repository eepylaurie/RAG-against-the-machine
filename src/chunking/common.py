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
