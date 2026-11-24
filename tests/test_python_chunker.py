import ast

import pytest

from src.chunking.python_chunker import (
    chunk_python,
    _definition_children,
    _definition_header_end,
    _definition_needs_splitting,
    _definition_pieces,
    _is_definition,
    _line_span,
    _parse_module,
    _sibling_pieces,
    _split_definition,
    _statement_start_line,
)
from src.chunking.common import line_start_offsets
from tests.helpers import assert_valid_spans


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
        "# trailing comment\n",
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


@pytest.mark.parametrize(
    "source",
    [
        "def example():\n    pass\n",
        "async def example():\n    pass\n",
        "class Example:\n    pass\n",
    ],
)
def test_is_definition_accepts_functions_and_classes(source: str) -> None:
    module = ast.parse(source)

    assert _is_definition(module.body[0])


@pytest.mark.parametrize(
    "source",
    [
        "value = 42\n",
        "if True:\n    pass\n",
        "for item in items:\n    pass\n",
    ],
)
def test_is_definition_rejects_other_statements(source: str) -> None:
    module = ast.parse(source)

    assert not _is_definition(module.body[0])


def test_definition_header_end_includes_function_docstring() -> None:
    source = (
        "def example():\n"
        '    """Function documentation."""\n'
        "    return 42\n"
    )
    module = ast.parse(source)
    statement = module.body[0]

    assert isinstance(
        statement,
        (ast.FunctionDef, ast.AsyncFunctionDef, ast.ClassDef),
    )
    assert _definition_header_end(statement) == 2


def test_definition_header_end_includes_class_docstring() -> None:
    source = "class Example:\n" '    """Class documentation."""\n' "    pass\n"
    module = ast.parse(source)
    statement = module.body[0]

    assert isinstance(
        statement,
        (ast.FunctionDef, ast.AsyncFunctionDef, ast.ClassDef),
    )
    assert _definition_header_end(statement) == 2


def test_definition_header_end_excludes_body_without_docstring() -> None:
    source = "def example():\n" "    value = 42\n" "    return value\n"
    module = ast.parse(source)
    statement = module.body[0]

    assert isinstance(
        statement,
        (ast.FunctionDef, ast.AsyncFunctionDef, ast.ClassDef),
    )
    assert _definition_header_end(statement) == 1


def test_definition_header_end_includes_async_function_docstring() -> None:
    source = (
        "async def example():\n"
        '    """Async function documentation."""\n'
        "    await perform_task()\n"
    )
    module = ast.parse(source)
    statement = module.body[0]

    assert isinstance(
        statement,
        (ast.FunctionDef, ast.AsyncFunctionDef, ast.ClassDef),
    )
    assert _definition_header_end(statement) == 2


def test_definition_header_end_excludes_blank_lines_before_body() -> None:
    source = (
        "def example():\n"
        "\n"
        "    # implementation comment\n"
        "    value = 42\n"
        "    return value\n"
    )
    module = ast.parse(source)
    statement = module.body[0]

    assert isinstance(
        statement,
        (ast.FunctionDef, ast.AsyncFunctionDef, ast.ClassDef),
    )
    assert _definition_header_end(statement) == 3


def test_definition_children_excludes_function_docstring() -> None:
    source = "def example():\n" '    """Documentation."""\n' "    return 42\n"
    module = ast.parse(source)
    statement = module.body[0]

    assert isinstance(statement, ast.FunctionDef)
    children = _definition_children(statement)

    assert len(children) == 1
    assert isinstance(children[0], ast.Return)


def test_definition_children_excludes_class_docstring() -> None:
    source = "class Example:\n" '    """Documentation."""\n' "    value = 42\n"
    module = ast.parse(source)
    statement = module.body[0]

    assert isinstance(statement, ast.ClassDef)
    children = _definition_children(statement)

    assert len(children) == 1
    assert isinstance(children[0], ast.Assign)


def test_definition_children_keeps_body_without_docstring() -> None:
    source = "def example():\n    return 42\n"
    module = ast.parse(source)
    statement = module.body[0]

    assert isinstance(statement, ast.FunctionDef)
    children = _definition_children(statement)

    assert len(children) == 1
    assert isinstance(children[0], ast.Return)


def test_definition_children_handles_empty_body() -> None:
    source = "def example():\n    pass\n"
    module = ast.parse(source)
    statement = module.body[0]

    assert isinstance(statement, ast.FunctionDef)
    children = _definition_children(statement)

    assert len(children) == 1
    assert isinstance(children[0], ast.Pass)


def test_definition_header_end_handles_one_line_function() -> None:
    source = "def example(): return 42\n"
    module = ast.parse(source)
    statement = module.body[0]

    assert isinstance(statement, ast.FunctionDef)
    assert _definition_header_end(statement) == 1


def test_sibling_pieces_keeps_one_line_definition_intact() -> None:
    source = "def example(): return 42\n" "def another(): pass\n"
    module = ast.parse(source)

    pieces = _sibling_pieces(source, module.body, line_start_offsets(source))

    assert pieces == [
        (0, len("def example(): return 42\n")),
        (len("def example(): return 42\n"), len(source)),
    ]


def test_definition_pieces_keeps_header_and_docstring_together() -> None:
    source = (
        "def example():\n"
        '    """Documentation."""\n'
        "    first = 1\n"
        "    second = 2\n"
        "    return first + second\n"
    )
    module = ast.parse(source)
    statement = module.body[0]

    assert isinstance(statement, ast.FunctionDef)
    pieces = _definition_pieces(
        source,
        statement,
        line_start_offsets(source),
    )

    assert pieces[0] == (
        0,
        len("def example():\n" '    """Documentation."""\n'),
    )
    assert len(pieces) == 4
    assert pieces[1:] == [
        (40, 54),
        (54, 69),
        (69, 95),
    ]


def test_definition_pieces_handles_definition_without_docstring() -> None:
    source = "def example():\n" "    first = 1\n" "    return first\n"
    module = ast.parse(source)
    statement = module.body[0]

    assert isinstance(statement, ast.FunctionDef)
    pieces = _definition_pieces(
        source,
        statement,
        line_start_offsets(source),
    )

    assert pieces == [
        (0, len("def example():\n")),
        (len("def example():\n"), len("def example():\n    first = 1\n")),
        (len("def example():\n    first = 1\n"), len(source)),
    ]


def test_definition_pieces_handles_one_line_function() -> None:
    source = "def example(): return 42\n"
    module = ast.parse(source)
    statement = module.body[0]

    assert isinstance(statement, ast.FunctionDef)
    pieces = _definition_pieces(
        source,
        statement,
        line_start_offsets(source),
    )

    assert pieces == [(0, len(source))]


def test_definition_needs_splitting_when_too_large() -> None:
    source = "def example():\n" "    first = 1\n" "    second = 2\n"
    module = ast.parse(source)
    statement = module.body[0]

    assert isinstance(statement, ast.FunctionDef)
    assert _definition_needs_splitting(
        source,
        statement,
        max_chunk_size=10,
    )


def test_definition_does_not_need_splitting_when_it_fits() -> None:
    source = "def example(): pass\n"
    module = ast.parse(source)
    statement = module.body[0]

    assert isinstance(statement, ast.FunctionDef)
    assert not _definition_needs_splitting(
        source,
        statement,
        max_chunk_size=100,
    )


def test_definition_pieces_can_be_packed_with_size_limit() -> None:
    source = "def example():\n" "    first = 1\n" "    second = 2\n"
    module = ast.parse(source)
    statement = module.body[0]

    assert isinstance(statement, ast.FunctionDef)
    pieces = _definition_pieces(
        source,
        statement,
        line_start_offsets(source),
    )

    assert pieces[0] == (0, len("def example():\n"))
    assert all(end - start <= 20 for start, end in pieces[1:])


def test_nested_definition_is_detected() -> None:
    source = (
        "def outer():\n"
        "    def inner():\n"
        "        return 42\n"
        "    return inner()\n"
    )
    module = ast.parse(source)
    outer = module.body[0]

    assert isinstance(outer, ast.FunctionDef)
    inner = outer.body[0]

    assert isinstance(inner, ast.FunctionDef)
    assert _definition_needs_splitting(
        source,
        inner,
        max_chunk_size=10,
    )


def test_split_definition_keeps_fitting_definition_intact() -> None:
    source = "def example():\n" "    return 42\n"
    module = ast.parse(source)
    statement = module.body[0]

    assert isinstance(statement, ast.FunctionDef)
    pieces = _split_definition(
        source,
        statement,
        line_start_offsets(source),
        max_chunk_size=100,
    )

    assert pieces == [(0, len(source))]


def test_split_definition_splits_oversized_function() -> None:
    source = (
        "def example():\n"
        "    first = 1\n"
        "    second = 2\n"
        "    third = 3\n"
    )
    module = ast.parse(source)
    statement = module.body[0]

    assert isinstance(statement, ast.FunctionDef)
    pieces = _split_definition(
        source,
        statement,
        line_start_offsets(source),
        max_chunk_size=20,
    )

    assert len(pieces) > 1
    assert pieces[0] == (0, len("def example():\n"))
    assert all(end - start <= 20 for start, end in pieces)


def test_split_definition_recursively_splits_nested_function() -> None:
    source = (
        "def outer():\n"
        "    def inner():\n"
        "        first = 1\n"
        "        second = 2\n"
        "        third = 3\n"
        "    return inner()\n"
    )
    module = ast.parse(source)
    statement = module.body[0]

    assert isinstance(statement, ast.FunctionDef)
    pieces = _split_definition(
        source,
        statement,
        line_start_offsets(source),
        max_chunk_size=35,
    )

    assert len(pieces) > 2
    assert all(end - start <= 35 for start, end in pieces)


def test_split_definition_preserves_comments_between_statements() -> None:
    source = (
        "def example():\n"
        "    first = 1\n"
        "    # Explanation for the next statement.\n"
        "    second = 2\n"
    )
    module = ast.parse(source)
    statement = module.body[0]

    assert isinstance(statement, ast.FunctionDef)
    pieces = _split_definition(
        source,
        statement,
        line_start_offsets(source),
        max_chunk_size=60,
    )

    chunk_text = [source[start:end] for start, end in pieces]

    assert any(
        "# Explanation for the next statement." in chunk
        for chunk in chunk_text
    )


def test_split_definition_splits_oversized_leaf_statement() -> None:
    source = (
        "def example():\n"
        "    value = (\n"
        "        'a' * 100\n"
        "    )\n"
        "    return value\n"
    )
    module = ast.parse(source)
    statement = module.body[0]

    assert isinstance(statement, ast.FunctionDef)
    pieces = _split_definition(
        source,
        statement,
        line_start_offsets(source),
        max_chunk_size=30,
    )

    assert len(pieces) > 2
    assert all(end - start <= 30 for start, end in pieces)


def test_split_definition_recursively_splits_oversized_method() -> None:
    source = (
        "class Example:\n"
        "    def first(self):\n"
        "        return 1\n"
        "    def second(self):\n"
        "        first = 1\n"
        "        second = 2\n"
        "        third = 3\n"
    )
    module = ast.parse(source)
    statement = module.body[0]

    assert isinstance(statement, ast.ClassDef)
    pieces = _split_definition(
        source,
        statement,
        line_start_offsets(source),
        max_chunk_size=45,
    )

    assert len(pieces) > 2
    assert all(end - start <= 45 for start, end in pieces)


def test_split_definition_keeps_docstring_with_header() -> None:
    source = (
        "def example():\n"
        '    """Explain what this function does."""\n'
        "    first = 1\n"
        "    second = 2\n"
        "    third = 3\n"
    )
    module = ast.parse(source)
    statement = module.body[0]

    assert isinstance(statement, ast.FunctionDef)
    pieces = _split_definition(
        source,
        statement,
        line_start_offsets(source),
        max_chunk_size=60,
    )

    first_chunk = source[pieces[0][0]:pieces[0][1]]

    assert '"""Explain what this function does."""' in first_chunk
    assert "def example():" in first_chunk
    assert all(end - start <= 60 for start, end in pieces)


def test_split_definition_joins_header_with_first_statement_when_it_fits() -> (
    None
):
    source = (
        "def example():\n"
        "    first = 1\n"
        "    second = 2\n"
        "    third = 3\n"
    )
    module = ast.parse(source)
    statement = module.body[0]

    assert isinstance(statement, ast.FunctionDef)
    pieces = _split_definition(
        source,
        statement,
        line_start_offsets(source),
        max_chunk_size=30,
    )

    first_chunk = source[pieces[0][0]:pieces[0][1]]

    assert "def example():" in first_chunk
    assert "first = 1" in first_chunk
    assert all(end - start <= 30 for start, end in pieces)


def test_sibling_pieces_preserves_trailing_comments() -> None:
    source = "value = 42\n" "# Final explanation.\n"
    module = ast.parse(source)

    pieces = _sibling_pieces(
        source,
        module.body,
        line_start_offsets(source),
    )

    chunk_text = [source[start:end] for start, end in pieces]

    assert any("# Final explanation." in chunk for chunk in chunk_text)


def test_chunk_python_keeps_fitting_function_intact() -> None:
    source = (
        "def greet(name):\n"
        "    message = f'Hello, {name}!'\n"
        "    return message\n"
    )

    spans = chunk_python(source, max_chunk_size=200)

    assert len(spans) == 1
    assert source[spans[0][0]:spans[0][1]] == source


def test_split_definition_handles_multiline_decorator() -> None:
    source = (
        "def outer():\n"
        "    @decorator(\n"
        "        option_one=True,\n"
        "        option_two=True,\n"
        "    )\n"
        "    def inner():\n"
        "        return 42\n"
        "    return inner()\n"
    )

    module = ast.parse(source)
    statement = module.body[0]

    assert isinstance(statement, ast.FunctionDef)

    spans = _split_definition(
        source,
        statement,
        line_start_offsets(source),
        max_chunk_size=100,
    )

    assert_valid_spans(source, spans, max_chunk_size=100)
    assert any(
        "@decorator(\n" in source[start:end]
        and "def inner():" in source[start:end]
        for start, end in spans
    )
