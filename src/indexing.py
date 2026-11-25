
"""Collect source-code and documentation chunks for indexing."""

import re
from pathlib import Path

from tqdm import tqdm

from src.chunking import Chunk
from src.chunking.markdown_chunker import chunk_markdown
from src.chunking.python_chunker import chunk_python


SUPPORTED_EXTENSIONS = {".py", ".md", ".txt"}

Heading = tuple[int, int, str]
IncludeContext = tuple[int, int, str, list[Heading]]


def _extract_heading_context(text: str) -> list[Heading]:
    """Return Markdown headings with their character positions."""
    heading_pattern = re.compile(r"^(#{1,6})\s+(.+?)\s*#*\s*$")
    headings: list[Heading] = []
    offset = 0

    for line in text.splitlines(keepends=True):
        match = heading_pattern.match(line)

        if match is not None:
            level = len(match.group(1))
            headings.append((offset, level, match.group(2).strip()))

        offset += len(line)

    return headings


def _parse_include_contexts(root: Path) -> dict[Path, list[IncludeContext]]:
    """Map included file paths to tagged spans and their parent context."""
    contexts: dict[Path, list[IncludeContext]] = {}

    heading_pattern = re.compile(r"^(#{1,6})\s+(.+?)\s*#*\s*$")
    tab_pattern = re.compile(r'^\s*===\s+"(.+?)"\s*$')
    include_pattern = re.compile(r'^\s*--8<--\s+"([^"]+)"\s*$')

    for parent in sorted(root.rglob("*.md")):
        text = parent.read_text(encoding="utf-8")
        heading_stack: list[tuple[int, str]] = []
        tab_label = ""

        for line in text.splitlines():
            heading_match = heading_pattern.match(line)

            if heading_match:
                level = len(heading_match.group(1))
                heading = heading_match.group(2).strip()

                heading_stack = [
                    item for item in heading_stack if item[0] < level
                ]
                heading_stack.append((level, heading))
                tab_label = ""
                continue

            tab_match = tab_pattern.match(line)

            if tab_match:
                tab_label = tab_match.group(1).strip()
                continue

            include_match = include_pattern.match(line)

            if not include_match:
                continue

            include_path = include_match.group(1)

            if ":" not in include_path:
                continue

            relative_path, tag = include_path.rsplit(":", 1)
            target = (root / relative_path).resolve()

            if not target.is_relative_to(root.resolve()):
                continue

            if not target.is_file():
                continue

            included_text = target.read_text(encoding="utf-8")
            start_marker = f"# --8<-- [start:{tag}]"
            end_marker = f"# --8<-- [end:{tag}]"

            start = included_text.find(start_marker)

            if start == -1:
                continue

            end = included_text.find(end_marker, start + len(start_marker))

            if end == -1:
                continue

            start += len(start_marker)

            context_parts = [heading for _, heading in heading_stack]

            if tab_label:
                context_parts.append(tab_label)

            included_headings = _extract_heading_context(
                included_text[start:end]
            )

            context = " ".join(context_parts)

            if not context:
                continue

            contexts.setdefault(target, []).append(
                (start, end, context, included_headings)
            )

    return contexts


def collect_chunks(
    corpus_path: str | Path,
    max_chunk_size: int,
) -> list[Chunk]:
    """Read supported corpus files and convert their spans into chunks.

    File paths are stored relative to the current working directory so
    they match the paths used in the provided datasets.
    """
    root = Path(corpus_path)

    if not root.is_dir():
        raise FileNotFoundError(f"Corpus directory not found: {root}")

    include_contexts = _parse_include_contexts(root)
    chunks: list[Chunk] = []

    files = sorted(
        path
        for path in root.rglob("*")
        if path.is_file() and path.suffix.lower() in SUPPORTED_EXTENSIONS
    )

    for path in tqdm(files, desc="Indexing files", unit="file"):
        text = path.read_text(encoding="utf-8")
        relative_path = path.as_posix()

        if path.suffix.lower() == ".py":
            spans = chunk_python(text, max_chunk_size)
        else:
            spans = chunk_markdown(text, max_chunk_size)

        for span in spans:
            chunk = Chunk.from_span(relative_path, text, span)

            overlaps = [
                (
                    min(chunk.end, end) - max(chunk.start, start),
                    context,
                    headings,
                    start,
                )
                for start, end, context, headings in include_contexts.get(
                    path.resolve(), []
                )
                if chunk.start < end and chunk.end > start
            ]

            max_overlap = max(
                (overlap for overlap, _, _, _ in overlaps),
                default=0,
            )

            matching_contexts: list[str] = []

            for overlap, context, headings, span_start in overlaps:
                if overlap != max_overlap:
                    continue

                relative_position = chunk.start - span_start
                heading_stack: list[tuple[int, str]] = []

                for position, level, heading in headings:
                    if position > relative_position:
                        break

                    heading_stack = [
                        item for item in heading_stack if item[0] < level
                    ]
                    heading_stack.append((level, heading))

                heading_context = " ".join(
                    heading for _, heading in heading_stack
                )
                full_context = " ".join(
                    part for part in (context, heading_context) if part
                )
                matching_contexts.append(full_context)

            if matching_contexts:
                chunk = Chunk(
                    file_path=chunk.file_path,
                    start=chunk.start,
                    end=chunk.end,
                    text=chunk.text,
                    search_context=" ".join(dict.fromkeys(matching_contexts)),
                )

            chunks.append(chunk)

    return chunks
