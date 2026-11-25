"""Tests for retrieval evaluation metrics."""

import pytest

from src.evaluation import calculate_iou, evaluate_retrieval
from src.models import MinimalSource


def make_source(
    file_path: str,
    start: int,
    end: int,
) -> MinimalSource:
    return MinimalSource(
        file_path=file_path,
        first_character_index=start,
        last_character_index=end,
    )


def test_calculate_iou_identical_ranges() -> None:
    retrieved = make_source("docs/example.md", 10, 20)
    reference = make_source("docs/example.md", 10, 20)

    assert calculate_iou(retrieved, reference) == 1.0


def test_calculate_iou_partial_overlap() -> None:
    retrieved = make_source("docs/example.md", 10, 20)
    reference = make_source("docs/example.md", 15, 25)

    assert calculate_iou(retrieved, reference) == pytest.approx(1 / 3)


def test_calculate_iou_different_files() -> None:
    retrieved = make_source("docs/first.md", 10, 20)
    reference = make_source("docs/second.md", 10, 20)

    assert calculate_iou(retrieved, reference) == 0.0


def test_calculate_iou_no_overlap() -> None:
    retrieved = make_source("docs/example.md", 10, 20)
    reference = make_source("docs/example.md", 20, 30)

    assert calculate_iou(retrieved, reference) == 0.0


def test_evaluate_retrieval_all_references_matched() -> None:
    retrieved = [
        make_source("docs/first.md", 10, 20),
        make_source("docs/second.md", 30, 40),
    ]
    references = [
        make_source("docs/first.md", 10, 20),
        make_source("docs/second.md", 30, 40),
    ]

    assert evaluate_retrieval(retrieved, references) == 1.0


def test_evaluate_retrieval_partial_recall() -> None:
    retrieved = [make_source("docs/first.md", 10, 20)]
    references = [
        make_source("docs/first.md", 10, 20),
        make_source("docs/second.md", 30, 40),
    ]

    assert evaluate_retrieval(retrieved, references) == 0.5


def test_evaluate_retrieval_no_references() -> None:
    retrieved = [make_source("docs/first.md", 10, 20)]

    assert evaluate_retrieval(retrieved, []) == 0.0


def test_evaluate_retrieval_does_not_double_count() -> None:
    retrieved = [
        make_source("docs/first.md", 10, 20),
        make_source("docs/first.md", 10, 20),
    ]
    references = [make_source("docs/first.md", 10, 20)]

    assert evaluate_retrieval(retrieved, references) == 1.0
