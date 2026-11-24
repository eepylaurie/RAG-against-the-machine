"""Split Python source code into spans while preserving source offsets."""

import ast

from src.chunking.common import Span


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
    previous_end_line = 0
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

    return pieces
