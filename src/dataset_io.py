"""Read and write the JSON files used by the RAG system."""

from pathlib import Path

from pydantic import BaseModel, ValidationError

from src.models import (
    RagDataset,
    StudentSearchResults,
    StudentSearchResultsAndAnswer,
)


class DatasetError(Exception):
    """Raised when a file cannot be read, parsed or written."""


def load_dataset(path: str | Path) -> RagDataset:
    """Load a JSON question dataset into a RagDataset.

    The file may contain answered questions, unanswered questions,
    or a mix of both.
    """
    file_path = Path(path)
    try:
        text = file_path.read_text(encoding="utf-8")
    except FileNotFoundError:
        raise DatasetError(f"File not found: {file_path}") from None
    except UnicodeDecodeError as exc:
        raise DatasetError(f"File is not valid UTF-8: {file_path}") from exc
    except OSError as exc:
        raise DatasetError(f"Cannot read {file_path}: {exc}") from exc

    try:
        return RagDataset.model_validate_json(text)
    except ValidationError as exc:
        raise DatasetError(f"Invalid dataset {file_path}:\n{exc}") from exc


def load_search_results(path: str | Path) -> StudentSearchResults:
    """Load search results from a JSON file."""
    file_path = Path(path)

    try:
        text = file_path.read_text(encoding="utf-8")
    except FileNotFoundError:
        raise DatasetError(f"File not found: {file_path}") from None
    except UnicodeDecodeError as exc:
        raise DatasetError(
            f"File is not valid UTF-8: {file_path}"
        ) from exc
    except OSError as exc:
        raise DatasetError(f"Cannot read {file_path}: {exc}") from exc

    try:
        return StudentSearchResults.model_validate_json(text)
    except ValidationError as exc:
        raise DatasetError(
            f"Invalid search results {file_path}:\n{exc}"
        ) from exc


def _save_model(model: BaseModel, path: str | Path) -> None:
    """Write a Pydantic model to a JSON file, creating folders if needed."""
    file_path = Path(path)
    try:
        file_path.parent.mkdir(parents=True, exist_ok=True)
        file_path.write_text(
            model.model_dump_json(indent=2) + "\n", encoding="utf-8"
        )
    except OSError as exc:
        raise DatasetError(f"Cannot write {file_path}: {exc}") from exc


def save_search_results(
    results: StudentSearchResults, path: str | Path
) -> None:
    """Save search results (sources only) as JSON."""
    _save_model(results, path)


def save_search_results_and_answers(
    results: StudentSearchResultsAndAnswer, path: str | Path
) -> None:
    """Save search results together with generated answers as JSON."""
    _save_model(results, path)
