"""Tests for answer generation and source extraction."""

from pathlib import Path
from typing import Any, cast
from unittest.mock import Mock

import pytest
import torch

from transformers import PreTrainedModel, PreTrainedTokenizer

from src.answer import (
    AnswerError,
    build_prompt,
    extract_source_text,
    _fit_context_to_token_budget,
    generate_answer,
)
from src.models import MinimalSource


def test_extract_source_text(tmp_path: Path) -> None:
    """Extract the exact character range from a corpus file."""
    corpus_path = tmp_path / "corpus"
    corpus_path.mkdir()

    source_file = corpus_path / "example.py"
    source_file.write_text("first line\nsecond line\n", encoding="utf-8")

    source = MinimalSource(
        file_path="example.py",
        first_character_index=11,
        last_character_index=22,
    )

    result = extract_source_text(source, corpus_path)

    assert result == "second line"


def test_extract_source_text_from_nested_file(tmp_path: Path) -> None:
    """Resolve source paths inside nested corpus directories."""
    corpus_path = tmp_path / "corpus"
    nested_path = corpus_path / "docs"
    nested_path.mkdir(parents=True)

    (nested_path / "guide.md").write_text(
        "# Heading\nSome documentation.",
        encoding="utf-8",
    )

    source = MinimalSource(
        file_path="docs/guide.md",
        first_character_index=10,
        last_character_index=29,
    )

    result = extract_source_text(source, corpus_path)

    assert result == "Some documentation."


def test_extract_source_text_missing_file(tmp_path: Path) -> None:
    """Raise AnswerError when the source file does not exist."""
    source = MinimalSource(
        file_path="missing.py",
        first_character_index=0,
        last_character_index=5,
    )

    with pytest.raises(AnswerError):
        extract_source_text(source, tmp_path)


@pytest.mark.parametrize(
    ("start", "end"),
    [
        (-1, 5),
        (0, 100),
        (5, 5),
        (6, 5),
    ],
)
def test_extract_source_text_invalid_offsets(
    tmp_path: Path,
    start: int,
    end: int,
) -> None:
    """Raise AnswerError when source offsets are invalid."""
    corpus_path = tmp_path / "corpus"
    corpus_path.mkdir()
    (corpus_path / "example.py").write_text("hello", encoding="utf-8")

    source = MinimalSource(
        file_path="example.py",
        first_character_index=start,
        last_character_index=end,
    )

    with pytest.raises(AnswerError):
        extract_source_text(source, corpus_path)


def test_build_prompt() -> None:
    """Include the question and all retrieved contexts in the messages."""
    messages = build_prompt(
        "What is vLLM?",
        [
            "vLLM is a high-throughput inference engine.",
            "It supports PagedAttention.",
        ],
    )

    assert len(messages) == 2
    assert messages[0]["role"] == "system"
    assert messages[1]["role"] == "user"

    assert "only the retrieved source passages" in messages[0]["content"]
    assert "What is vLLM?" in messages[1]["content"]
    assert "[Source 1]" in messages[1]["content"]
    assert (
        "vLLM is a high-throughput inference engine." in messages[1]["content"]
    )
    assert "[Source 2]" in messages[1]["content"]
    assert "It supports PagedAttention." in messages[1]["content"]


def test_build_prompt_without_context() -> None:
    """Build a valid prompt when no source passages were retrieved."""
    messages = build_prompt("What is vLLM?", [])

    assert len(messages) == 2
    assert "What is vLLM?" in messages[1]["content"]
    assert "Retrieved source passages:" in messages[1]["content"]


def test_generate_answer() -> None:
    """Test answer generation and decoding of newly generated tokens."""
    tokenizer_mock = Mock()
    model_mock = Mock()

    input_tokens = torch.tensor([[1, 2, 3]])
    output_tokens = torch.tensor([[1, 2, 3, 4, 5]])

    tokenizer_mock.apply_chat_template.side_effect = [
        [1, 2, 3],
        {
            "input_ids": input_tokens,
            "attention_mask": torch.ones_like(input_tokens),
        },
    ]
    tokenizer_mock.eos_token_id = 0
    tokenizer_mock.decode.return_value = "  The answer is 42.  "

    model_mock.generate.return_value = output_tokens

    answer = generate_answer(
        question="What is the answer?",
        contexts=["The answer is 42."],
        tokenizer=cast(PreTrainedTokenizer, tokenizer_mock),
        model=cast(PreTrainedModel, model_mock),
        device=torch.device("cpu"),
        max_new_tokens=128,
    )

    assert answer == "The answer is 42."

    tokenizer_mock.decode.assert_called_once()
    decoded_tokens = tokenizer_mock.decode.call_args.args[0]
    assert torch.equal(decoded_tokens, torch.tensor([4, 5]))

    model_mock.generate.assert_called_once()


def test_fit_context_to_token_budget_preserves_ranked_contexts() -> None:
    """Keep the highest-ranked passages when the budget is exceeded."""
    tokenizer_mock = Mock()

    def count_tokens(
        messages: list[dict[str, str]], **kwargs: Any
    ) -> list[int]:
        content = " ".join(message["content"] for message in messages)
        return list(range(len(content.split())))

    tokenizer_mock.apply_chat_template.side_effect = count_tokens

    contexts = [
        "first relevant passage",
        "second relevant passage",
        "third relevant passage",
    ]

    one_context_messages = build_prompt("What is vLLM?", contexts[:1])
    one_context_text = " ".join(
        message["content"] for message in one_context_messages
    )
    budget = len(one_context_text.split())

    selected = _fit_context_to_token_budget(
        "What is vLLM?",
        contexts,
        cast(PreTrainedTokenizer, tokenizer_mock),
        max_input_tokens=budget,
    )

    assert selected == ["first relevant passage"]


def test_fit_context_to_token_budget_raises_without_context() -> None:
    """Raise an error when even the question exceeds the token budget."""
    tokenizer_mock = Mock()
    tokenizer_mock.apply_chat_template.return_value = list(range(100))

    with pytest.raises(
        AnswerError,
        match="question exceeds the model's input token budget",
    ):
        _fit_context_to_token_budget(
            "What is vLLM?",
            [],
            cast(PreTrainedTokenizer, tokenizer_mock),
            max_input_tokens=50,
        )
