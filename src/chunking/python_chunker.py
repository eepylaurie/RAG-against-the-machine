"""Split Python source code into spans while preserving source offsets."""

import ast

from src.chunking.common import Span, line_start_offsets, pack_spans


def _parse_module(text: str) -> ast.Module | None:
    """Parse Python source code into an abstract syntax tree.

    A leading byte order mark is removed for parsing only. The original
    source text remains unchanged so that character offsets stay valid.

    Args:
        text: Complete Python source text.

    Returns:
        The parsed module, or None if the source cannot be parsed.
    """
    source = text.removeprefix("\ufeff")

    try:
        return ast.parse(source)
    except (SyntaxError, ValueError, RecursionError, UnicodeEncodeError):
        return None


def _line_span(offsets: list[int], first_line: int, last_line: int) -> Span:
    """Convert AST line numbers into a character span.

    AST line numbers are one-based and inclusive. The returned span uses
    zero-based character offsets and an exclusive end position.

    Args:
        offsets: Line-start offsets, including the final text boundary.
        first_line: First AST line number.
        last_line: Last AST line number.

    Returns:
        The character span covering the specified lines.

    Raises:
        ValueError: If the line numbers are invalid or outside the source.
    """
    if not 1 <= first_line <= last_line < len(offsets):
        raise ValueError(f"Invalid AST line range: {first_line}-{last_line}")

    return offsets[first_line - 1], offsets[last_line]


def _statement_start_line(statement: ast.stmt) -> int:
    """Return the first source line belonging to a statement.

    Decorated definitions start at their first decorator rather than
    at the function or class declaration.

    Args:
        statement: An AST statement.

    Returns:
        The one-based starting line number.
    """
    if (
        isinstance(
            statement,
            (ast.FunctionDef, ast.AsyncFunctionDef, ast.ClassDef),
        )
        and statement.decorator_list
    ):
        return min(decorator.lineno for decorator in statement.decorator_list)

    return statement.lineno


def _sibling_pieces(
    text: str,
    statements: list[ast.stmt],
    offsets: list[int],
    previous_end_line: int = 0,
    final_end_line: int | None = None,
) -> list[Span]:
    """Group sibling statements while preserving source gaps.

    Comments between statements belong to the following statement.
    Blank-only gaps remain separate spans. Same-line statements
    remain grouped together.

    Args:
        text: Complete Python source text.
        statements: Statements belonging to the same AST body.
        offsets: Source offsets for each line.

    Returns:
        Ordered, non-overlapping source spans.
    """
    pieces: list[Span] = []
    lines = text.splitlines(keepends=True)

    for statement in statements:
        start_line = _statement_start_line(statement)
        end_line = statement.end_lineno

        if end_line is None:
            continue

        gap_start = previous_end_line + 1
        gap_end = start_line - 1

        if gap_start <= gap_end:
            has_comment = any(
                lines[line_number - 1].lstrip().startswith("#")
                for line_number in range(gap_start, gap_end + 1)
            )

            if has_comment:
                start_line = gap_start
            else:
                pieces.append(
                    (
                        offsets[gap_start - 1],
                        offsets[gap_end],
                    )
                )

        start = offsets[start_line - 1]
        end = offsets[end_line]

        if pieces and start_line <= previous_end_line:
            previous_start, previous_end = pieces[-1]
            pieces[-1] = (previous_start, max(previous_end, end))
        else:
            pieces.append((start, end))

        previous_end_line = max(previous_end_line, end_line)

    final_line = final_end_line or len(lines)

    if previous_end_line < final_line:
        trailing_lines = lines[previous_end_line:final_line]

        has_comment = any(
            line.lstrip().startswith("#") for line in trailing_lines
        )
        contains_only_comments_and_blanks = all(
            not line.strip() or line.lstrip().startswith("#")
            for line in trailing_lines
        )

        if has_comment and contains_only_comments_and_blanks:
            trailing_start = offsets[previous_end_line]
            trailing_end = offsets[final_line]

            if trailing_start < trailing_end:
                pieces.append((trailing_start, trailing_end))

    return pieces


def _is_definition(statement: ast.stmt) -> bool:
    """Check whether a statement is a function or class definition.

    Args:
        statement: AST statement to inspect.

    Returns:
        True for function, async function, and class definitions.
    """
    return isinstance(
        statement,
        (ast.FunctionDef, ast.AsyncFunctionDef, ast.ClassDef),
    )


def _definition_header_end(
    statement: ast.FunctionDef | ast.AsyncFunctionDef | ast.ClassDef,
) -> int:
    """Return the last source line belonging to a definition header.

    The header includes the definition signature and optional docstring.

    Args:
        statement: Function or class definition.

    Returns:
        One-based inclusive ending line of the header.
    """
    if (
        statement.body
        and isinstance(statement.body[0], ast.Expr)
        and isinstance(statement.body[0].value, ast.Constant)
        and isinstance(statement.body[0].value.value, str)
    ):
        return statement.body[0].end_lineno or statement.lineno

    if statement.body:
        first_body_line = _statement_start_line(statement.body[0])

        if first_body_line == statement.lineno:
            return statement.lineno

        return first_body_line - 1

    return statement.end_lineno or statement.lineno


def _definition_children(
    statement: ast.FunctionDef | ast.AsyncFunctionDef | ast.ClassDef,
) -> list[ast.stmt]:
    """Return definition body statements after its optional docstring.

    Args:
        statement: Function or class definition.

    Returns:
        Body statements, excluding the docstring when present.
    """
    body = statement.body

    if (
        body
        and isinstance(body[0], ast.Expr)
        and isinstance(body[0].value, ast.Constant)
        and isinstance(body[0].value.value, str)
    ):
        return body[1:]

    return body


def _definition_pieces(
    text: str,
    statement: ast.FunctionDef | ast.AsyncFunctionDef | ast.ClassDef,
    offsets: list[int],
) -> list[Span]:
    """Split a definition into its header and body source pieces.

    The definition header and optional docstring stay together.
    Remaining body statements are grouped by their source positions.

    Args:
        text: Complete Python source text.
        statement: Function, async function, or class definition.
        offsets: Source offsets for each line.

    Returns:
        Ordered source spans covering the definition.
    """
    header_end_line = _definition_header_end(statement)
    definition_start_line = _statement_start_line(statement)

    header = (
        offsets[definition_start_line - 1],
        offsets[header_end_line],
    )
    pieces = [header]

    children = _definition_children(statement)

    if children and header_end_line < children[0].lineno:
        pieces.extend(
            _sibling_pieces(
                text,
                children,
                offsets,
                previous_end_line=header_end_line,
                final_end_line=statement.end_lineno,
            )
        )

    return pieces


def _definition_needs_splitting(
    text: str,
    statement: ast.FunctionDef | ast.AsyncFunctionDef | ast.ClassDef,
    max_chunk_size: int,
) -> bool:
    """Check whether a definition exceeds the maximum chunk size.

    Args:
        text: Complete Python source text.
        statement: Function, async function, or class definition.
        max_chunk_size: Maximum allowed number of characters.

    Returns:
        True if the definition's source span is too large.
    """
    start_line = _statement_start_line(statement)
    end_line = statement.end_lineno

    if end_line is None:
        return False

    offsets = line_start_offsets(text)
    start = offsets[start_line - 1]
    end = offsets[end_line]

    return end - start > max_chunk_size


def _split_definition(
    text: str,
    statement: ast.FunctionDef | ast.AsyncFunctionDef | ast.ClassDef,
    offsets: list[int],
    max_chunk_size: int,
) -> list[Span]:
    """Recursively split an oversized function or class definition.

    Definitions that fit remain intact. Oversized definitions are
    divided into header and body pieces, opening nested definitions
    recursively when necessary.

    Args:
        text: Complete Python source text.
        statement: Function, async function, or class definition.
        offsets: Source offsets for each line.
        max_chunk_size: Maximum allowed chunk size.

    Returns:
        Source spans representing the definition.
    """
    start_line = _statement_start_line(statement)
    end_line = statement.end_lineno

    if end_line is None:
        return []

    start = offsets[start_line - 1]
    end = offsets[end_line]

    if end - start <= max_chunk_size:
        return [(start, end)]

    pieces = _definition_pieces(text, statement, offsets)
    children = _definition_children(statement)

    if not children:
        return pack_spans(text, pieces, max_chunk_size)

    header_end_line = _definition_header_end(statement)
    result = [pieces[0]]

    body_pieces = _sibling_pieces(
        text,
        children,
        offsets,
        previous_end_line=header_end_line,
        final_end_line=end_line,
    )

    for piece_start, piece_end in body_pieces:
        child = next(
            (
                candidate
                for candidate in children
                if offsets[_statement_start_line(candidate) - 1] >= piece_start
                and offsets[_statement_start_line(candidate) - 1] < piece_end
            ),
            None,
        )

        if child is None:
            result.append((piece_start, piece_end))
            continue

        child_start = offsets[_statement_start_line(child) - 1]

        if isinstance(
            child,
            (ast.FunctionDef, ast.AsyncFunctionDef, ast.ClassDef),
        ) and _definition_needs_splitting(
            text,
            child,
            max_chunk_size,
        ):
            if piece_start < child_start:
                result.append((piece_start, child_start))

            result.extend(
                _split_definition(
                    text,
                    child,
                    offsets,
                    max_chunk_size,
                )
            )
        else:
            result.append((piece_start, piece_end))

    return pack_spans(text, result, max_chunk_size)


def chunk_python(text: str, max_chunk_size: int) -> list[Span]:
    """Split Python source code into syntax-aware chunks.

    Valid Python definitions are kept intact when possible. Oversized
    functions and classes are recursively split into smaller pieces.
    Source that cannot be parsed falls back to ordinary text splitting.

    Args:
        text: Complete Python source text.
        max_chunk_size: Maximum allowed number of characters per chunk.

    Returns:
        Ordered source spans, each within the maximum chunk size.
    """
    module = _parse_module(text)
    offsets = line_start_offsets(text)

    if module is None or not module.body:
        if not text:
            return []

        return pack_spans(text, [(0, len(text))], max_chunk_size)

    pieces = _sibling_pieces(text, module.body, offsets)
    result: list[Span] = []

    for piece_start, piece_end in pieces:
        statement = next(
            (
                candidate
                for candidate in module.body
                if offsets[_statement_start_line(candidate) - 1] >= piece_start
                and offsets[_statement_start_line(candidate) - 1] < piece_end
            ),
            None,
        )

        if statement is None:
            result.append((piece_start, piece_end))
            continue

        statement_start = offsets[_statement_start_line(statement) - 1]

        if (
            _is_definition(statement)
            and statement.end_lineno is not None
            and offsets[statement.end_lineno] - statement_start
            > max_chunk_size
        ):
            if piece_start < statement_start:
                result.append((piece_start, statement_start))

            if isinstance(
                statement,
                (ast.FunctionDef, ast.AsyncFunctionDef, ast.ClassDef),
            ):
                result.extend(
                    _split_definition(
                        text,
                        statement,
                        offsets,
                        max_chunk_size,
                    )
                )
        else:
            result.append((piece_start, piece_end))

    return pack_spans(text, result, max_chunk_size)
