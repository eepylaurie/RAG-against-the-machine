import json
from pathlib import Path

import pytest

from src.dataset_io import (
    DatasetError,
    load_dataset,
    load_search_results,
    save_search_results,
    save_search_results_and_answers,
)
from src.models import (
    AnsweredQuestion,
    MinimalAnswer,
    MinimalSearchResults,
    MinimalSource,
    StudentSearchResults,
    StudentSearchResultsAndAnswer,
    UnansweredQuestion,
)

SOURCE = {
    "file_path": "a.py",
    "first_character_index": 0,
    "last_character_index": 9,
}


def write_json(path: Path, data: object) -> Path:
    """Write test data to a JSON file and return its path."""
    path.write_text(json.dumps(data), encoding="utf-8")
    return path


def make_source() -> MinimalSource:
    """Build a small source used by several tests."""
    return MinimalSource(
        file_path="a.py", first_character_index=0, last_character_index=9
    )


def test_load_answered_dataset(tmp_path: Path) -> None:
    data = {
        "rag_questions": [
            {
                "question_id": "1",
                "question": "q?",
                "sources": [SOURCE],
                "answer": "a",
            },
        ]
    }
    dataset = load_dataset(write_json(tmp_path / "d.json", data))
    assert isinstance(dataset.rag_questions[0], AnsweredQuestion)


def test_load_unanswered_dataset(tmp_path: Path) -> None:
    data = {"rag_questions": [{"question_id": "1", "question": "q?"}]}
    dataset = load_dataset(write_json(tmp_path / "d.json", data))
    assert isinstance(dataset.rag_questions[0], UnansweredQuestion)
    assert not isinstance(dataset.rag_questions[0], AnsweredQuestion)


def test_load_mixed_dataset(tmp_path: Path) -> None:
    data = {
        "rag_questions": [
            {
                "question_id": "1",
                "question": "q1",
                "sources": [SOURCE],
                "answer": "a",
            },
            {"question_id": "2", "question": "q2"},
        ]
    }
    dataset = load_dataset(write_json(tmp_path / "d.json", data))
    kinds = [type(q) for q in dataset.rag_questions]
    assert kinds == [AnsweredQuestion, UnansweredQuestion]


def test_load_accepts_str_path(tmp_path: Path) -> None:
    path = write_json(tmp_path / "d.json", {"rag_questions": []})
    assert load_dataset(str(path)).rag_questions == []


def test_load_missing_file(tmp_path: Path) -> None:
    with pytest.raises(DatasetError, match="not found"):
        load_dataset(tmp_path / "missing.json")


def test_load_directory_instead_of_file(tmp_path: Path) -> None:
    with pytest.raises(DatasetError):
        load_dataset(tmp_path)


def test_load_malformed_json(tmp_path: Path) -> None:
    path = tmp_path / "bad.json"
    path.write_text("{ this is not json", encoding="utf-8")
    with pytest.raises(DatasetError, match="Invalid dataset"):
        load_dataset(path)


def test_load_wrong_structure(tmp_path: Path) -> None:
    path = write_json(tmp_path / "d.json", {"questions": []})
    with pytest.raises(DatasetError, match="rag_questions"):
        load_dataset(path)


def test_load_not_utf8(tmp_path: Path) -> None:
    path = tmp_path / "d.json"
    path.write_bytes(b"\xff\xfe\x00bad")
    with pytest.raises(DatasetError, match="UTF-8"):
        load_dataset(path)


def test_load_search_results(tmp_path: Path) -> None:
    """Load valid search results from JSON."""
    data = {
        "search_results": [
            {
                "question_id": "1",
                "question": "q?",
                "retrieved_sources": [SOURCE],
            }
        ],
        "k": 5,
    }
    results = load_search_results(write_json(tmp_path / "results.json", data))

    assert results.k == 5
    assert len(results.search_results) == 1
    assert results.search_results[0].question_id == "1"
    assert results.search_results[0].retrieved_sources[0] == make_source()


def test_load_search_results_accepts_str_path(tmp_path: Path) -> None:
    """Accept a string instead of a Path."""
    path = write_json(
        tmp_path / "results.json",
        {"search_results": [], "k": 5},
    )

    assert load_search_results(str(path)).search_results == []


def test_load_search_results_missing_file(tmp_path: Path) -> None:
    with pytest.raises(DatasetError, match="not found"):
        load_search_results(tmp_path / "missing.json")


def test_load_search_results_malformed_json(tmp_path: Path) -> None:
    path = tmp_path / "bad.json"
    path.write_text("{ invalid json", encoding="utf-8")

    with pytest.raises(DatasetError, match="Invalid search results"):
        load_search_results(path)


def test_load_search_results_wrong_structure(tmp_path: Path) -> None:
    path = write_json(tmp_path / "bad.json", {"questions": []})

    with pytest.raises(DatasetError):
        load_search_results(path)


def test_load_search_results_not_utf8(tmp_path: Path) -> None:
    path = tmp_path / "bad.json"
    path.write_bytes(b"\xff\xfe\x00bad")

    with pytest.raises(DatasetError, match="UTF-8"):
        load_search_results(path)


def test_save_search_results_exact_json(tmp_path: Path) -> None:
    results = StudentSearchResults(
        search_results=[
            MinimalSearchResults(
                question_id="1",
                question="q?",
                retrieved_sources=[make_source()],
            )
        ],
        k=5,
    )
    out = tmp_path / "out.json"
    save_search_results(results, out)
    assert json.loads(out.read_text(encoding="utf-8")) == {
        "search_results": [
            {
                "question_id": "1",
                "question": "q?",
                "retrieved_sources": [SOURCE],
            }
        ],
        "k": 5,
    }


def test_save_answers_exact_json(tmp_path: Path) -> None:
    results = StudentSearchResultsAndAnswer(
        search_results=[
            MinimalAnswer(
                question_id="1",
                question="q?",
                retrieved_sources=[make_source()],
                answer="hi",
            )
        ],
        k=3,
    )
    out = tmp_path / "out.json"
    save_search_results_and_answers(results, out)
    assert json.loads(out.read_text(encoding="utf-8")) == {
        "search_results": [
            {
                "question_id": "1",
                "question": "q?",
                "retrieved_sources": [SOURCE],
                "answer": "hi",
            }
        ],
        "k": 3,
    }


def test_save_creates_missing_folders(tmp_path: Path) -> None:
    out = tmp_path / "a" / "b" / "out.json"
    save_search_results(StudentSearchResults(search_results=[], k=1), out)
    assert out.exists()


def test_saved_results_can_be_read_back(tmp_path: Path) -> None:
    out = tmp_path / "out.json"
    original = StudentSearchResults(
        search_results=[
            MinimalSearchResults(
                question_id="1",
                question="q?",
                retrieved_sources=[make_source()],
            )
        ],
        k=5,
    )
    save_search_results(original, out)
    text = out.read_text(encoding="utf-8")
    assert StudentSearchResults.model_validate_json(text) == original


def test_save_to_unwritable_path(tmp_path: Path) -> None:
    blocker = tmp_path / "file.txt"
    blocker.write_text("x", encoding="utf-8")
    results = StudentSearchResults(search_results=[], k=1)
    with pytest.raises(DatasetError):
        save_search_results(results, blocker / "out.json")
