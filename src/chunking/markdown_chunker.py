"""Split Markdown and plain text into chunks while preserving
source offsets.
"""

import re
from typing import Final, NamedTuple

from src.chunking.common import (
    Span,
    line_start_offsets,
    pack_spans,
    validate_max_chunk_size,
)

_KIND_HEADING: Final = "heading"
_KIND_BLANK: Final = "blank"
_KIND_TEXT: Final = "text"
_KIND_FENCE: Final = "fence"

_FENCE_OPEN = re.compile(r"^[ \t]*(`{3,}|~{3,})(.*)$")
_FENCE_CLOSE = re.compile(r"^[ \t]*(`{3,}|~{3,})[ \t]*$")
_HEADING_PATTERN = re.compile(r"^ {0,3}#{1,6}(?:[ \t]|$)")


class _Line(NamedTuple):
    """Represent a source line with its offsets and classification.

    Attributes:
        start: Starting character index of the line.
        end: Ending character index of the line (exclusive).
        kind: Classification of the line (heading, blank, text, or fence).
        fence_id: Identifier of the fenced code block, or -1 if not in a fence.
    """

    start: int
    end: int
    kind: str
    fence_id: int


def _strip_line_break(line: str) -> str:
    """Remove one trailing line ending from a line."""
    if line.endswith("\r\n"):
        return line[:-2]
    if line.endswith(("\n", "\r")):
        return line[:-1]
    return line


def _fence_opening(body: str) -> tuple[str, int] | None:
    """Identify a valid fenced code block opening line.

    Args:
        body: Line content without its trailing line ending.

    Returns:
        A tuple containing the fence marker and its length, or None if
        the line does not open a valid fence.
    """
    match = _FENCE_OPEN.match(body)
    if match is None:
        return None
    marker, info = match.groups()
    if marker[0] == "`" and "`" in info:
        return None
    return marker[0], len(marker)


def _closes_fence(body: str, fence: tuple[str, int]) -> bool:
    """Check whether a line closes an existing fenced code block.

    Args:
        body: Line content without its trailing line ending.
        fence: Opening fence marker and its length.

    Returns:
        True if the line closes the fence, otherwise False.
    """
    match = _FENCE_CLOSE.match(body)
    if match is None:
        return False
    marker = match.group(1)
    return marker[0] == fence[0] and len(marker) >= fence[1]


def _label_lines(text: str) -> list[_Line]:
    """Classify source lines while preserving their original offsets.

    Fenced code blocks are identified before headings so that Markdown
    syntax inside a fence is treated as code rather than document structure.

    Args:
        text: Complete source text.

    Returns:
        A list of classified lines with their character offsets.
    """
    lines: list[_Line] = []
    open_fence: tuple[str, int] | None = None
    fence_id = -1
    offsets = line_start_offsets(text)
    for start, end in zip(offsets, offsets[1:]):
        raw = text[start:end]
        body = _strip_line_break(raw)
        if open_fence is not None:
            lines.append(_Line(start, end, _KIND_FENCE, fence_id))
            if _closes_fence(body, open_fence):
                open_fence = None
            continue
        opening = _fence_opening(body)
        if opening is not None:
            open_fence = opening
            fence_id += 1
            lines.append(_Line(start, end, _KIND_FENCE, fence_id))
        elif _HEADING_PATTERN.match(body):
            lines.append(_Line(start, end, _KIND_HEADING, -1))
        elif raw.isspace():
            lines.append(_Line(start, end, _KIND_BLANK, -1))
        else:
            lines.append(_Line(start, end, _KIND_TEXT, -1))
    return lines


def _span_of(lines: list[_Line]) -> Span:
    """Return the span covering the first through the last line."""
    return (lines[0].start, lines[-1].end)


def _split_sections(lines: list[_Line]) -> list[list[_Line]]:
    """Divide lines into sections, starting a new section at each heading."""
    sections: list[list[_Line]] = []
    current: list[_Line] = []
    for line in lines:
        if line.kind == _KIND_HEADING and current:
            sections.append(current)
            current = []
        current.append(line)
    if current:
        sections.append(current)
    return sections


def _group_runs(lines: list[_Line]) -> list[list[_Line]]:
    """Group consecutive lines with the same kind and fence identifier."""
    runs: list[list[_Line]] = []
    for line in lines:
        previous = runs[-1][0] if runs else None
        if (
            previous is not None
            and previous.kind == line.kind
            and previous.fence_id == line.fence_id
        ):
            runs[-1].append(line)
        else:
            runs.append([line])
    return runs


def _run_pieces(run: list[_Line], max_chunk_size: int) -> list[Span]:
    """Convert a run of lines into spans within the chunk size limit.

    Oversized fenced code blocks are divided into individual line spans.
    """
    start, end = _span_of(run)
    if run[0].kind == _KIND_FENCE and end - start > max_chunk_size:
        return [(line.start, line.end) for line in run]
    return [(start, end)]


def _section_pieces(section: list[_Line], max_chunk_size: int) -> list[Span]:
    """Divide a section into pieces without exceeding the size limit.

    Heading are joined with their following content when possible.
    Fence code blocks are kept intact when they fit within the limit.
    """
    start, end = _span_of(section)
    if end - start <= max_chunk_size:
        return [(start, end)]

    runs = _group_runs(section)
    pieces: list[Span] = []
    index = 0
    if runs[0][0].kind == _KIND_HEADING:
        heading_end = _span_of(runs[0])[1]
        index = 1
        if index < len(runs) and runs[index][0].kind == _KIND_BLANK:
            heading_end = _span_of(runs[index])[1]
            index += 1
        if index < len(runs):
            first_run_end = _span_of(runs[index])[1]
            if first_run_end - start <= max_chunk_size:
                heading_end = first_run_end
                index += 1
        pieces.append((start, heading_end))
    for run in runs[index:]:
        pieces.extend(_run_pieces(run, max_chunk_size))
    return pieces


def chunk_markdown(text: str, max_chunk_size: int) -> list[Span]:
    """Split Markdown or plain text into chunks while preserving
    source offsets.

    Sections are separated at headings. Fitting fenced code blocks are
    kept intact, while oversized content is divided into smaller pieces.

    Args:
        text: Complete source text to chunk.
        max_chunk_size: Maximum allowed number of characters per chunk.

    Returns:
        A list of non-empty spans identifying chunks in the original text.

    Raises:
        ValueError: If max_chunk_size is less than 1.
    """
    validate_max_chunk_size(max_chunk_size)
    pieces: list[Span] = []
    for section in _split_sections(_label_lines(text)):
        pieces.extend(_section_pieces(section, max_chunk_size))
    return pack_spans(text, pieces, max_chunk_size)
