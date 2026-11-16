"""Tests for src.chunking.markdown_chunker."""

import pytest

from src.chunking.common import Span
from src.chunking.markdown_chunker import _label_lines, chunk_markdown
from tests.helpers import assert_valid_spans

LINE_ENDINGS = ["\n", "\r\n", "\r"]
SIZES = [1, 2, 3, 5, 10, 50, 2000]

# A fenced block of 51 characters with a blank line inside it.
FENCE_51 = "```\n" + "z" * 20 + "\n\n" + "z" * 20 + "\n```\n"
# A fenced block of 49 characters with a blank line inside it.
FENCE_49 = "```\n" + "w" * 19 + "\n\n" + "w" * 19 + "\n```\n"
# A fenced block of 31 characters with a blank line inside it.
FENCE_31 = "```\n" + "k" * 10 + "\n\n" + "k" * 10 + "\n```\n"


def run_chunker(text: str, size: int) -> list[Span]:
    spans = chunk_markdown(text, size)
    assert_valid_spans(text, spans, size)
    return spans


def kinds(text: str) -> list[str]:
    return [line.kind for line in _label_lines(text)]


def with_ending(text: str, ending: str) -> str:
    return text.replace("\n", ending)


def assert_not_cut(spans: list[Span], start: int, end: int) -> None:
    for chunk_start, chunk_end in spans:
        assert (
            not start < chunk_start < end
        ), f"chunk starts inside [{start}, {end}) at {chunk_start}"
        assert (
            not start < chunk_end < end
        ), f"chunk ends inside [{start}, {end}) at {chunk_end}"


def fence_extents(text: str) -> list[Span]:
    extents: dict[int, Span] = {}
    for line in _label_lines(text):
        if line.fence_id >= 0:
            start = extents.get(line.fence_id, (line.start, line.end))[0]
            extents[line.fence_id] = (start, line.end)
    return list(extents.values())


@pytest.mark.parametrize("ending", [*LINE_ENDINGS, ""])
@pytest.mark.parametrize(
    ("line", "kind"),
    [
        ("# Title", "heading"),
        ("## Title", "heading"),
        ("###### Title", "heading"),
        ("#", "heading"),
        ("##", "heading"),
        ("#\tTab", "heading"),
        (" # one space", "heading"),
        ("  # two spaces", "heading"),
        ("   # three spaces", "heading"),
        ("# trailing hashes ##", "heading"),
        ("#hashtag", "text"),
        ("####### seven", "text"),
        ("#!/bin/bash", "text"),
        ("    # four spaces", "text"),
        ("\t# tab", "text"),
        ("plain text", "text"),
        ("- list item", "text"),
        ("| a | b |", "text"),
        ("<!-- comment -->", "text"),
        ("```", "fence"),
        ("```python", "fence"),
        ("~~~", "fence"),
        ("~~~~ info", "fence"),
        ("````", "fence"),
        ("```  ", "fence"),
        ("  ```", "fence"),
        ("    ```bash", "fence"),
        ("\t```", "fence"),
        ("``` inline ```", "text"),
        ("``", "text"),
        ("~~", "text"),
        ("   ", "blank"),
        ("\t", "blank"),
        ("\x0c", "blank"),
    ],
)
def test_label_single_line(line: str, kind: str, ending: str) -> None:
    assert kinds(line + ending) == [kind]


@pytest.mark.parametrize("ending", LINE_ENDINGS)
def test_lines_inside_a_fence_are_fence_lines(ending: str) -> None:
    text = with_ending("```\n# a\n\n    # b\n```\n# real\n", ending)
    assert kinds(text) == ["fence"] * 5 + ["heading"]


@pytest.mark.parametrize("ending", LINE_ENDINGS)
@pytest.mark.parametrize(
    ("closer", "closes"),
    [
        ("```", True),
        ("  ```", True),
        ("\t```", True),
        ("````", True),
        ("``` ", True),
        ("``", False),
        ("~~~", False),
        ("```python", False),
        ("``` x", False),
    ],
)
def test_which_lines_close_a_fence(
    closer: str, closes: bool, ending: str
) -> None:
    text = with_ending(f"```\ncode\n{closer}\n# h\n", ending)
    assert kinds(text)[-1] == ("heading" if closes else "fence")


def test_four_backtick_fence_may_contain_three_backticks() -> None:
    text = "````md\n```\n# x\n```\n````\n# h\n"
    assert kinds(text) == ["fence"] * 5 + ["heading"]


def test_tilde_fence_needs_at_least_as_many_tildes() -> None:
    assert kinds("~~~~\n~~~\n# x\n~~~~\n# h\n") == ["fence"] * 4 + ["heading"]


def test_fence_is_only_closed_by_its_own_character() -> None:
    assert kinds("~~~\n```\n# x\n~~~\n# h\n") == ["fence"] * 4 + ["heading"]


def test_back_to_back_fences_get_different_numbers() -> None:
    lines = _label_lines("```\na\n```\n```\nb\n```\n")
    assert [line.fence_id for line in lines] == [0, 0, 0, 1, 1, 1]


def test_lines_outside_fences_have_no_fence_number() -> None:
    lines = _label_lines("a\n```\nb\n```\nc\n")
    assert [line.fence_id for line in lines] == [-1, 0, 0, 0, -1]


def test_unclosed_fence_swallows_the_rest_of_the_file() -> None:
    assert kinds("text\n```\n# a\n# b\n") == [
        "text",
        "fence",
        "fence",
        "fence",
    ]


def test_blank_lines_inside_a_fence_are_fence_lines() -> None:
    assert kinds("```\n\n   \n```\n") == ["fence"] * 4


def test_blank_lines_outside_a_fence_are_blank() -> None:
    assert kinds("a\n\n \nb\n") == ["text", "blank", "blank", "text"]


def test_mixed_line_endings_are_labeled() -> None:
    assert kinds("# a\r\ntext\rmore\n") == ["heading", "text", "text"]


def test_labels_cover_the_whole_text() -> None:
    text = "# a\r\n\ttext\r\n\n```\nx\n```"
    lines = _label_lines(text)
    assert lines[0].start == 0 and lines[-1].end == len(text)
    for previous, current in zip(lines, lines[1:]):
        assert previous.end == current.start


def test_empty_text_gives_no_chunks() -> None:
    assert run_chunker("", 100) == []


@pytest.mark.parametrize("text", ["   ", "\n\n", "  \n\t\n", "\x0c\n"])
def test_whitespace_only_text_gives_no_chunks(text: str) -> None:
    assert run_chunker(text, 100) == []


@pytest.mark.parametrize("size", [0, -1, -100])
@pytest.mark.parametrize("text", ["", "# Title\n\nbody\n"])
def test_invalid_size_is_rejected(text: str, size: int) -> None:
    with pytest.raises(ValueError, match="max_chunk_size"):
        chunk_markdown(text, size)


@pytest.mark.parametrize("ending", LINE_ENDINGS)
def test_short_file_is_one_chunk(ending: str) -> None:
    text = with_ending("# Title\n\nSome text.\n", ending)
    assert run_chunker(text, 2000) == [(0, len(text))]


def test_short_file_without_trailing_newline() -> None:
    text = "# Title\n\nSome text."
    assert run_chunker(text, 2000) == [(0, len(text))]


def test_file_without_headings_is_one_chunk_when_it_fits() -> None:
    text = "Just some text.\n\nAnd a second paragraph.\n"
    assert run_chunker(text, 2000) == [(0, len(text))]


def test_heading_only_file() -> None:
    text = "# Only a heading\n"
    assert run_chunker(text, 2000) == [(0, len(text))]


def make_section(title: str, char: str) -> str:
    return f"# {title}\n\n" + char * 20 + "\n\n"


@pytest.mark.parametrize("ending", LINE_ENDINGS)
def test_sections_that_do_not_fit_together_split_at_headings(
    ending: str,
) -> None:
    text = with_ending(
        make_section("A", "a")
        + make_section("B", "b")
        + make_section("C", "c"),
        ending,
    )
    i_b, i_c = text.index("# B"), text.index("# C")
    size = max(i_b, i_c - i_b, len(text) - i_c)
    assert run_chunker(text, size) == [(0, i_b), (i_b, i_c), (i_c, len(text))]


@pytest.mark.parametrize("ending", LINE_ENDINGS)
def test_small_sections_are_merged(ending: str) -> None:
    text = with_ending(
        make_section("A", "a")
        + make_section("B", "b")
        + make_section("C", "c"),
        ending,
    )
    i_c = text.index("# C")
    assert run_chunker(text, i_c) == [(0, i_c), (i_c, len(text))]
    assert run_chunker(text, len(text)) == [(0, len(text))]


def test_every_split_chunk_starts_with_its_heading() -> None:
    text = (
        make_section("A", "a")
        + make_section("B", "b")
        + make_section("C", "c")
    )
    spans = run_chunker(text, 30)
    assert len(spans) == 3
    assert [text[start:start + 2] for start, _ in spans] == ["# "] * 3


@pytest.mark.parametrize("level", [1, 2, 3, 4, 5, 6])
def test_heading_levels(level: int) -> None:
    text = "intro text here\n\n" + "#" * level + " Head\n\nbody body\n"
    cut = text.index("#")
    size = max(cut, len(text) - cut)
    assert run_chunker(text, size) == [(0, cut), (cut, len(text))]


def test_consecutive_headings_are_separate_sections() -> None:
    text = "# A\n## B\n### C\n"
    assert run_chunker(text, 2000) == [(0, len(text))]
    assert run_chunker(text, 8) == [(0, 4), (4, 9), (9, 15)]


def test_preamble_before_the_first_heading() -> None:
    text = "intro text here\n\n# A\n\nbody\n"
    cut = text.index("# A")
    size = max(cut, len(text) - cut)
    assert run_chunker(text, size) == [(0, cut), (cut, len(text))]


def test_leading_blank_lines_may_be_left_out() -> None:
    text = "\n\n# A\n\ntext\n"
    assert run_chunker(text, len(text)) == [(0, len(text))]
    assert run_chunker(text, len(text) - 2) == [(2, len(text))]


@pytest.mark.parametrize(
    "indent",
    [" ", "   "],
)
def test_indented_heading_up_to_three_spaces_is_a_heading(
    indent: str,
) -> None:
    fake = indent + "# fake\n"
    text = "# A\n\n" + "a" * 20 + "\n" + fake + "b" * 20 + "\n"
    cut = text.index(fake)
    assert run_chunker(text, 40) == [(0, cut), (cut, len(text))]


@pytest.mark.parametrize("indent", ["    ", "\t"])
def test_heading_indented_four_spaces_or_tab_is_not_a_heading(
    indent: str,
) -> None:
    fake = indent + "# fake\n"
    text = "# A\n\n" + "a" * 20 + "\n" + fake + "b" * 20 + "\n"
    cut = text.index(fake) + len(fake)
    assert run_chunker(text, 40) == [(0, cut), (cut, len(text))]


def test_hash_lines_inside_a_fence_are_not_headings() -> None:
    fence = "```bash\n# comment one\n# comment two\n```\n"
    assert len(fence) == 40
    text = "# A\n\n" + fence + "\n## B\n\nbody\n"
    start = text.index("```bash")
    spans = run_chunker(text, 40)
    assert spans == [(0, start), (start, start + 40), (start + 40, len(text))]
    assert_not_cut(spans, start, start + 40)


def test_heading_after_an_unclosed_fence_is_not_detected() -> None:
    text = "```\ncode\n# not a heading\n"
    assert run_chunker(text, 2000) == [(0, len(text))]
    assert kinds(text) == ["fence"] * 3


def test_oversized_section_is_cut_at_blank_line_blocks() -> None:
    text = (
        "# T\n\n" + "a" * 30 + "\n\n" + "b" * 30 + "\n\n" + "c" * 30 + "\n"
    )
    cut = text.index("c" * 30)
    assert run_chunker(text, 70) == [(0, cut), (cut, len(text))]


def test_heading_stays_with_its_first_paragraph() -> None:
    text = (
        "# T\n\n" + "a" * 30 + "\n\n" + "b" * 30 + "\n\n" + "c" * 30 + "\n"
    )
    spans = run_chunker(text, 70)
    assert text[spans[0][0]:spans[0][1]].startswith("# T\n\n" + "a" * 30)


def test_heading_is_not_joined_when_the_pair_does_not_fit() -> None:
    text = (
        "# T\n\n" + "a" * 30 + "\n\n" + "b" * 30 + "\n\n" + "c" * 30 + "\n"
    )
    assert run_chunker(text, 35) == [(0, 5), (5, 37), (37, 69), (69, 100)]


def test_heading_followed_by_several_blank_lines() -> None:
    text = "# T\n\n\n\n" + "a" * 30 + "\n\n" + "b" * 30 + "\n"
    cut = text.index("b" * 30)
    assert run_chunker(text, 50) == [(0, cut), (cut, len(text))]


def test_regression_heading_is_not_stranded_at_the_end_of_a_chunk() -> None:
    section_x = (
        "# X\n\n" + "a" * 60 + "\n\n" + "b" * 74 + "\n\n"
    )
    section_y = (
        "## Y\n\n" + "c" * 49 + "\n\n" + "d" * 59 + "\n"
    )
    text = section_x + section_y
    i_b = text.index("b" * 74)
    i_y = text.index("## Y")
    i_d = text.index("d" * 59)
    spans = run_chunker(text, 100)
    assert spans == [(0, i_b), (i_b, i_y), (i_y, i_d), (i_d, len(text))]
    for start, end in spans:
        assert not text[start:end].rstrip().endswith("## Y")
    assert text[spans[2][0]:spans[2][1]].startswith("## Y\n\n" + "c" * 49)


def test_oversized_paragraph_is_cut_by_lines() -> None:
    text = "abcd\n" * 10
    assert run_chunker(text, 12) == [
        (0, 10), (10, 20), (20, 30), (30, 40), (40, 50),
    ]


def test_single_huge_line_is_cut_by_characters() -> None:
    text = "x" * 25 + "\n"
    assert run_chunker(text, 10) == [(0, 10), (10, 20), (20, 26)]


def test_table_is_cut_between_rows() -> None:
    text = "| a | b |\n" * 5
    assert run_chunker(text, 25) == [(0, 20), (20, 40), (40, 50)]
