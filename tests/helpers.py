from src.chunking.common import Span


def _is_blank(text: str) -> bool:
    return text == "" or text.isspace()


def assert_valid_spans(
    text: str, spans: list[Span], max_chunk_size: int
) -> None:
    previous_end = 0
    for start, end in spans:
        assert 0 <= start < end <= len(text), f"span {(start, end)} is invalid"
        assert end - start <= max_chunk_size, f"span {(start, end)} too long"
        assert not text[start:end].isspace(), f"span {(start, end)} is blank"
        assert start >= previous_end, f"span {(start, end)} overlaps/unordered"
        assert _is_blank(
            text[previous_end:start]
        ), f"non-whitespace characters lost before offset {start}"
        previous_end = end
    assert _is_blank(text[previous_end:]), "non-whitespace characters lost"
