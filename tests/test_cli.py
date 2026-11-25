"""Tests for the command-line interface."""

import json
from pathlib import Path
from unittest.mock import Mock, patch

import pytest
import torch

from src import __main__ as cli
from src.answer import AnswerError
from src.chunking.chunk import Chunk
from src.dataset_io import DatasetError
from src.models import (
    MinimalSearchResults,
    MinimalSource,
    StudentSearchResults,
)
from src.search import BM25Index


@pytest.mark.parametrize(
    ("query", "k", "max_new_tokens", "expected"),
    [
        ("", 5, 256, "Error: query cannot be empty."),
        ("   ", 5, 256, "Error: query cannot be empty."),
        ("What is vLLM?", 0, 256, "Error: k must be greater than 0."),
        ("What is vLLM?", -1, 256, "Error: k must be greater than 0."),
        (
            "What is vLLM?",
            5,
            0,
            "Error: max_new_tokens must be greater than 0.",
        ),
    ],
)
def test_answer_rejects_invalid_arguments(
    query: str,
    k: int,
    max_new_tokens: int,
    expected: str,
    capsys: pytest.CaptureFixture[str],
) -> None:
    """Reject invalid arguments without loading the index or model."""
    with patch.object(BM25Index, "load") as load_index:
        cli.answer(query, k=k, max_new_tokens=max_new_tokens)

    assert expected in capsys.readouterr().out
    load_index.assert_not_called()


def test_answer_missing_index(
    capsys: pytest.CaptureFixture[str],
) -> None:
    """Report a missing index without attempting model loading."""
    with (
        patch.object(
            BM25Index,
            "load",
            side_effect=FileNotFoundError,
        ),
        patch.object(cli, "load_model") as load_model_mock,
    ):
        cli.answer("What is vLLM?", index_path="missing.json")

    output = capsys.readouterr().out

    assert "Error: index not found at 'missing.json'." in output
    assert "Run the index command first." in output
    load_model_mock.assert_not_called()


def test_answer_invalid_index(
    capsys: pytest.CaptureFixture[str],
) -> None:
    """Report an invalid index without attempting model loading."""
    with (
        patch.object(
            BM25Index,
            "load",
            side_effect=json.JSONDecodeError("Invalid JSON", "", 0),
        ),
        patch.object(cli, "load_model") as load_model_mock,
    ):
        cli.answer("What is vLLM?", index_path="invalid.json")

    assert (
        "Error: could not load a valid index from 'invalid.json'."
        in capsys.readouterr().out
    )
    load_model_mock.assert_not_called()


def test_answer_no_search_results(
    capsys: pytest.CaptureFixture[str],
) -> None:
    """Stop when the index returns no relevant chunks."""
    index_mock = Mock()
    index_mock.search.return_value = []

    with (
        patch.object(BM25Index, "load", return_value=index_mock),
        patch.object(cli, "load_model") as load_model_mock,
    ):
        cli.answer("What is vLLM?")

    assert "No relevant sources found." in capsys.readouterr().out
    index_mock.search.assert_called_once_with("What is vLLM?", 5)
    load_model_mock.assert_not_called()


def test_answer_success(
    capsys: pytest.CaptureFixture[str],
) -> None:
    """Retrieve sources, generate an answer and display the results."""
    chunk = Chunk(
        file_path="docs/guide.md",
        start=0,
        end=28,
        text="vLLM is an inference engine.",
    )

    index_mock = Mock()
    index_mock.search.return_value = [chunk]

    tokenizer_mock = Mock()
    model_mock = Mock()
    device = torch.device("cpu")

    source_text = "vLLM is an inference engine."
    generated_text = "vLLM is a high-throughput inference engine."

    with (
        patch.object(BM25Index, "load", return_value=index_mock),
        patch.object(
            cli,
            "extract_source_text",
            return_value=source_text,
        ) as extract_mock,
        patch.object(
            cli,
            "load_model",
            return_value=(tokenizer_mock, model_mock, device),
        ) as load_model_mock,
        patch.object(
            cli,
            "generate_answer",
            return_value=generated_text,
        ) as generate_mock,
    ):
        cli.answer(
            "What is vLLM?",
            k=3,
            index_path="custom-index.json",
            corpus_path="custom-corpus",
            model_name="custom-model",
            max_new_tokens=128,
        )

    output = capsys.readouterr().out

    assert generated_text in output
    assert "Retrieved sources:" in output
    assert "docs/guide.md [0:28]" in output

    index_mock.search.assert_called_once_with("What is vLLM?", 3)
    extract_mock.assert_called_once_with(
        MinimalSource(
            file_path="docs/guide.md",
            first_character_index=0,
            last_character_index=28,
        ),
        "custom-corpus",
    )
    load_model_mock.assert_called_once_with("custom-model")
    generate_mock.assert_called_once_with(
        "What is vLLM?",
        [source_text],
        tokenizer_mock,
        model_mock,
        device,
        128,
    )


def test_answer_source_error(
    capsys: pytest.CaptureFixture[str],
) -> None:
    """Report source extraction errors without loading the model."""
    chunk = Chunk(
        file_path="missing.md",
        start=0,
        end=5,
        text="hello",
    )

    index_mock = Mock()
    index_mock.search.return_value = [chunk]

    with (
        patch.object(BM25Index, "load", return_value=index_mock),
        patch.object(
            cli,
            "extract_source_text",
            side_effect=AnswerError("Source file not found."),
        ),
        patch.object(cli, "load_model") as load_model_mock,
    ):
        cli.answer("What is vLLM?")

    assert "Error: Source file not found." in capsys.readouterr().out
    load_model_mock.assert_not_called()


def test_answer_model_loading_error(
    capsys: pytest.CaptureFixture[str],
) -> None:
    """Report model-loading errors without an unhandled exception."""
    chunk = Chunk(
        file_path="docs/guide.md",
        start=0,
        end=5,
        text="hello",
    )

    index_mock = Mock()
    index_mock.search.return_value = [chunk]

    with (
        patch.object(BM25Index, "load", return_value=index_mock),
        patch.object(cli, "extract_source_text", return_value="hello"),
        patch.object(
            cli,
            "load_model",
            side_effect=OSError("Model unavailable."),
        ),
    ):
        cli.answer("What is vLLM?")

    assert (
        "Error: could not generate an answer: Model unavailable."
        in capsys.readouterr().out
    )


def test_answer_dataset_success(
    tmp_path: Path, capsys: pytest.CaptureFixture[str]
) -> None:
    """Generate answers for a dataset and save the results."""
    source = MinimalSource(
        file_path="docs/guide.md",
        first_character_index=0,
        last_character_index=28,
    )
    search_results = StudentSearchResults(
        search_results=[
            MinimalSearchResults(
                question_id="1",
                question="What is vLLM?",
                retrieved_sources=[source],
            )
        ],
        k=5,
    )

    tokenizer_mock = Mock()
    model_mock = Mock()
    device = torch.device("cpu")

    with (
        patch.object(
            cli,
            "load_search_results",
            return_value=search_results,
        ),
        patch.object(
            cli,
            "load_model",
            return_value=(tokenizer_mock, model_mock, device),
        ) as load_model_mock,
        patch.object(
            cli,
            "extract_source_text",
            return_value="vLLM is an inference engine.",
        ) as extract_mock,
        patch.object(
            cli,
            "generate_answer",
            return_value="An inference engine.",
        ) as generate_mock,
        patch.object(
            cli,
            "save_search_results_and_answers",
        ) as save_mock,
    ):
        cli.answer_dataset(
            "search-results.json",
            save_directory=str(tmp_path),
            corpus_path="custom-corpus",
            model_name="custom-model",
            max_new_tokens=128,
        )

    output = capsys.readouterr().out

    assert "Processed 1 questions." in output
    assert "Answers saved to" in output

    load_model_mock.assert_called_once_with("custom-model")
    extract_mock.assert_called_once_with(source, "custom-corpus")
    generate_mock.assert_called_once_with(
        "What is vLLM?",
        ["vLLM is an inference engine."],
        tokenizer_mock,
        model_mock,
        device,
        128,
    )

    saved_results = save_mock.call_args.args[0]
    assert saved_results.k == 5
    assert len(saved_results.search_results) == 1
    assert saved_results.search_results[0].question_id == "1"
    assert saved_results.search_results[0].answer == "An inference engine."
    assert saved_results.search_results[0].retrieved_sources == [source]

    assert save_mock.call_args.args[1] == (tmp_path / "search-results.json")


def test_answer_dataset_rejects_invalid_max_new_tokens(
    capsys: pytest.CaptureFixture[str],
) -> None:
    """Reject invalid generation limits before loading search results."""
    with (
        patch.object(cli, "load_search_results") as load_mock,
        patch.object(cli, "load_model") as model_mock,
    ):
        cli.answer_dataset("results.json", max_new_tokens=0)

    assert "Error: max_new_tokens must be greater than 0." in (
        capsys.readouterr().out
    )
    load_mock.assert_not_called()
    model_mock.assert_not_called()


def test_answer_dataset_load_error(capsys: pytest.CaptureFixture[str]) -> None:
    """Report search-results loading errors without loading the model."""
    with (
        patch.object(
            cli,
            "load_search_results",
            side_effect=DatasetError("File not found: missing.json"),
        ),
        patch.object(cli, "load_model") as load_model_mock,
    ):
        cli.answer_dataset("missing.json")

    assert "Error: File not found: missing.json" in capsys.readouterr().out
    load_model_mock.assert_not_called()


def test_answer_dataset_model_loading_error(
    capsys: pytest.CaptureFixture[str],
) -> None:
    """Report model-loading errors without an unhandled exception."""
    search_results = StudentSearchResults(search_results=[], k=5)

    with (
        patch.object(
            cli,
            "load_search_results",
            return_value=search_results,
        ),
        patch.object(
            cli,
            "load_model",
            side_effect=OSError("Model unavailable."),
        ),
    ):
        cli.answer_dataset("results.json")

    assert "Error: could not load model: Model unavailable." in (
        capsys.readouterr().out
    )


def test_answer_dataset_source_error(
    capsys: pytest.CaptureFixture[str],
) -> None:
    """Stop processing when a source passage cannot be reconstructed."""
    source = MinimalSource(
        file_path="missing.md",
        first_character_index=0,
        last_character_index=5,
    )
    search_results = StudentSearchResults(
        search_results=[
            MinimalSearchResults(
                question_id="question-1",
                question="What is vLLM?",
                retrieved_sources=[source],
            )
        ],
        k=5,
    )

    with (
        patch.object(
            cli,
            "load_search_results",
            return_value=search_results,
        ),
        patch.object(
            cli,
            "load_model",
            return_value=(Mock(), Mock(), torch.device("cpu")),
        ),
        patch.object(
            cli,
            "extract_source_text",
            side_effect=AnswerError("Source file not found."),
        ),
        patch.object(cli, "save_search_results_and_answers") as save_mock,
    ):
        cli.answer_dataset("results.json")

    output = capsys.readouterr().out

    assert "Error answering question question-1" in output
    assert "Source file not found." in output
    save_mock.assert_not_called()


def test_answer_dataset_generation_error(
    capsys: pytest.CaptureFixture[str],
) -> None:
    """Report generation errors without saving incomplete results."""
    search_results = StudentSearchResults(
        search_results=[
            MinimalSearchResults(
                question_id="question-1",
                question="What is vLLM?",
                retrieved_sources=[],
            )
        ],
        k=5,
    )

    with (
        patch.object(
            cli,
            "load_search_results",
            return_value=search_results,
        ),
        patch.object(
            cli,
            "load_model",
            return_value=(Mock(), Mock(), torch.device("cpu")),
        ),
        patch.object(
            cli,
            "generate_answer",
            side_effect=AnswerError("Input exceeds token budget."),
        ),
        patch.object(cli, "save_search_results_and_answers") as save_mock,
    ):
        cli.answer_dataset("results.json")

    output = capsys.readouterr().out

    assert "Error answering question question-1" in output
    assert "Input exceeds token budget." in output
    save_mock.assert_not_called()
