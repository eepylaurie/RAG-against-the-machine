import ast

import pytest

from src.chunking.python_chunker import (
    _line_span,
    _parse_module,
    _sibling_pieces,
    _statement_start_line,
)
from src.chunking.common import line_start_offsets


def test_parse_module_returns_ast() -> None:
    result = _parse_module("import os\n")

    assert isinstance(result, ast.Module)


@pytest.mark.parametrize(
    "text",
    [
        "def broken(:\n    pass\n",
        "if True:\n",
        "print('unterminated)\n",
        "\x00",
    ],
)
def test_parse_module_returns_none_for_invalid_source(text: str) -> None:
    assert _parse_module(text) is None


def test_parse_module_handles_leading_bom() -> None:
    text = "\ufeffimport os\n"

    assert isinstance(_parse_module(text), ast.Module)


def test_line_span_converts_line_numbers_to_character_offsets() -> None:
    text = "import os\n\nprint('hello')\n"
    offsets = line_start_offsets(text)

    assert _line_span(offsets, 3, 3) == (11, 26)


def test_line_span_handles_unicode_before_statement() -> None:
    text = "# café 🌸\nprint('hello')\n"
    offsets = line_start_offsets(text)

    assert _line_span(offsets, 2, 2) == (9, len(text))


def test_line_span_rejects_invalid_line_numbers() -> None:
    offsets = line_start_offsets("print('hello')\n")

    with pytest.raises(ValueError):
        _line_span(offsets, 0, 1)

    with pytest.raises(ValueError):
        _line_span(offsets, 1, 2)


def test_statement_start_line_uses_definition_line() -> None:
    module = ast.parse("x = 1\n")

    assert _statement_start_line(module.body[0]) == 1


def test_statement_start_line_includes_decorators() -> None:
    module = ast.parse(
        "@staticmethod\n" "@cache\n" "def calculate():\n" "    return 42\n"
    )

    assert _statement_start_line(module.body[0]) == 1


def test_sibling_pieces_preserves_separate_statements() -> None:
    text = "first = 1\nsecond = 2\n"
    module = ast.parse(text)
    offsets = line_start_offsets(text)

    pieces = _sibling_pieces(text, module.body, offsets)

    assert [text[start:end] for start, end in pieces] == [
        "first = 1\n",
        "second = 2\n",
    ]


def test_sibling_pieces_keeps_decorators_with_definition() -> None:
    text = "@decorator\ndef example():\n    pass\n"
    module = ast.parse(text)
    offsets = line_start_offsets(text)

    pieces = _sibling_pieces(text, module.body, offsets)

    assert [text[start:end] for start, end in pieces] == [text]


def test_sibling_pieces_keeps_semicolon_statements_together() -> None:
    text = "first = 1; second = 2\nthird = 3\n"
    module = ast.parse(text)
    offsets = line_start_offsets(text)

    pieces = _sibling_pieces(text, module.body, offsets)

    assert [text[start:end] for start, end in pieces] == [
        "first = 1; second = 2\n",
        "third = 3\n",
    ]


def test_sibling_pieces_assign_inter_statement_comments_to_following() -> None:
    text = "first = 1\n" "\n" "# explanation\n" "second = 2\n"
    module = ast.parse(text)
    offsets = line_start_offsets(text)

    pieces = _sibling_pieces(text, module.body, offsets)

    assert [text[start:end] for start, end in pieces] == [
        "first = 1\n",
        "\n# explanation\nsecond = 2\n",
    ]


def test_sibling_pieces_keeps_trailing_comments_separate() -> None:
    text = "first = 1\n# trailing comment\n"
    module = ast.parse(text)
    offsets = line_start_offsets(text)

    pieces = _sibling_pieces(text, module.body, offsets)

    assert [text[start:end] for start, end in pieces] == [
        "first = 1\n",
    ]


def test_sibling_pieces_keeps_leading_comments_with_first_statement() -> None:
    text = "# license header\n\nimport os\n"
    module = ast.parse(text)
    offsets = line_start_offsets(text)

    pieces = _sibling_pieces(text, module.body, offsets)

    assert [text[start:end] for start, end in pieces] == [text]


def test_sibling_pieces_keeps_blank_lines_between_statements_separate() -> (
    None
):
    text = "first = 1\n\n\nsecond = 2\n"
    module = ast.parse(text)
    offsets = line_start_offsets(text)

    pieces = _sibling_pieces(text, module.body, offsets)

    assert [text[start:end] for start, end in pieces] == [
        "first = 1\n",
        "\n\n",
        "second = 2\n",
    ]
