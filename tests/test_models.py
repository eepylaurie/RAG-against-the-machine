import pytest
from pydantic import ValidationError

from src.models import (
    AnsweredQuestion,
    MinimalAnswer,
    MinimalSearchResults,
    MinimalSource,
    RagDataset,
    StudentSearchResults,
    StudentSearchResultsAndAnswer,
    UnansweredQuestion,
)


def test_unanswered_question_generates_id() -> None:
    question = UnansweredQuestion(question="What is vLLM?")

    assert question.question_id
    assert question.question == "What is vLLM?"


def test_unanswered_questions_get_unique_ids() -> None:
    first = UnansweredQuestion(question="Question 1")
    second = UnansweredQuestion(question="Question 2")

    assert first.question_id != second.question_id


def test_minimal_source() -> None:
    source = MinimalSource(
        file_path="README.md",
        first_character_index=0,
        last_character_index=100,
    )

    assert source.file_path == "README.md"
    assert source.first_character_index == 0
    assert source.last_character_index == 100


def test_answered_question() -> None:
    question = AnsweredQuestion(
        question="What is vLLM?",
        sources=[
            MinimalSource(
                file_path="README.md",
                first_character_index=0,
                last_character_index=100,
            )
        ],
        answer="vLLM is an inference engine.",
    )

    assert question.answer == "vLLM is an inference engine."
    assert len(question.sources) == 1


def test_minimal_search_results() -> None:
    results = MinimalSearchResults(
        question_id="question-1",
        question="What is vLLM?",
        retrieved_sources=[],
    )

    assert results.question == "What is vLLM?"
    assert results.retrieved_sources == []


def test_minimal_answer() -> None:
    answer = MinimalAnswer(
        question_id="question-1",
        question="What is vLLM?",
        retrieved_sources=[],
        answer="An inference engine.",
    )

    assert answer.answer == "An inference engine."


def test_student_search_results() -> None:
    results = StudentSearchResults(
        search_results=[],
        k=3,
    )

    assert results.k == 3


def test_student_search_results_and_answer() -> None:
    results = StudentSearchResultsAndAnswer(
        search_results=[
            MinimalAnswer(
                question_id="question-1",
                question="What is vLLM?",
                retrieved_sources=[],
                answer="An inference engine.",
            )
        ],
        k=3,
    )

    assert len(results.search_results) == 1


def test_rag_dataset() -> None:
    dataset = RagDataset(
        rag_questions=[
            UnansweredQuestion(question="Question 1"),
            AnsweredQuestion(
                question="Question 2",
                sources=[],
                answer="Answer 2",
            ),
        ]
    )

    assert len(dataset.rag_questions) == 2


def test_missing_required_field_is_rejected() -> None:
    invalid_data = {
        "question_id": "question-1",
        "retrieved_sources": [],
    }

    with pytest.raises(ValidationError):
        MinimalSearchResults.model_validate(invalid_data)


def test_json_serialization() -> None:
    question = UnansweredQuestion(question="What is vLLM?")

    data = question.model_dump(mode="json")

    assert data["question"] == "What is vLLM?"
    assert data["question_id"] == question.question_id
