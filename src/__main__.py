"""Command-line interface for the RAG application."""

import json
from pathlib import Path

import fire
from tqdm import tqdm

from src.answer import (
    AnswerError,
    DEFAULT_MODEL_NAME,
    extract_source_text,
    generate_answer,
    load_model,
)
from src.dataset_io import (
    DatasetError,
    load_dataset,
    load_search_results,
    save_search_results,
    save_search_results_and_answers,
)
from src.evaluation import evaluate_retrieval
from src.indexing import collect_chunks
from src.models import (
    AnsweredQuestion,
    MinimalAnswer,
    MinimalSearchResults,
    MinimalSource,
    StudentSearchResults,
    StudentSearchResultsAndAnswer,
)
from src.search import BM25Index


def index(
    max_chunk_size: int = 2000,
    corpus_path: str = "data/raw",
    index_path: str = "data/processed/bm25_index.json",
    b: float = 0.75,
) -> None:
    """Build and save the BM25 index from the source corpus."""
    chunks = collect_chunks(corpus_path, max_chunk_size)
    bm25_index = BM25Index(chunks, b=b)
    bm25_index.save(index_path)


def search(
    query: str,
    k: int = 5,
    index_path: str = "data/processed/bm25_index.json",
) -> None:
    """Search the index and display the most relevant source chunks."""
    if not query.strip():
        print("Error: query cannot be empty.")
        return

    if k <= 0:
        print("Error: k must be greater than 0.")
        return

    try:
        bm25_index = BM25Index.load(index_path)
    except FileNotFoundError:
        print(
            f"Error: index not found at '{index_path}'. "
            f"Run the index command first."
        )
        return
    except (json.JSONDecodeError, KeyError, TypeError, ValueError):
        print(f"Error: could not load a valid index from '{index_path}'.")
        return

    results = bm25_index.search(query, k)

    if not results:
        print("No relevant sources found.")
        return

    for rank, chunk in enumerate(results, start=1):
        print(f"\n{rank}. {chunk.file_path} [{chunk.start}:{chunk.end}]")
        print(chunk.text)


def answer(
    query: str,
    k: int = 5,
    index_path: str = "data/processed/bm25_index.json",
    corpus_path: str = "data/raw",
    model_name: str = DEFAULT_MODEL_NAME,
    max_new_tokens: int = 256,
) -> None:
    """Retrieve sources and generate an answer to a single question."""
    if not query.strip():
        print("Error: query cannot be empty.")
        return

    if k <= 0:
        print("Error: k must be greater than 0.")
        return

    if max_new_tokens <= 0:
        print("Error: max_new_tokens must be greater than 0.")
        return

    try:
        bm25_index = BM25Index.load(index_path)
    except FileNotFoundError:
        print(
            f"Error: index not found at '{index_path}'. "
            f"Run the index command first."
        )
        return
    except (json.JSONDecodeError, KeyError, TypeError, ValueError):
        print(f"Error: could not load a valid index from '{index_path}'.")
        return

    chunks = bm25_index.search(query, k)

    if not chunks:
        print("No relevant sources found.")
        return

    sources = [
        MinimalSource(
            file_path=chunk.file_path,
            first_character_index=chunk.start,
            last_character_index=chunk.end,
        )
        for chunk in chunks
    ]

    try:
        contexts = [
            extract_source_text(source, corpus_path) for source in sources
        ]
        tokenizer, model, device = load_model(model_name)
        generated_answer = generate_answer(
            query,
            contexts,
            tokenizer,
            model,
            device,
            max_new_tokens,
        )
    except AnswerError as exc:
        print(f"Error: {exc}")
        return
    except (OSError, ValueError, RuntimeError) as exc:
        print(f"Error: could not generate an answer: {exc}")
        return

    print("\nAnswer:")
    print(generated_answer)

    print("\nRetrieved sources:")
    for rank, source in enumerate(sources, start=1):
        print(
            f"{rank}. {source.file_path} "
            f"[{source.first_character_index}:"
            f"{source.last_character_index}]"
        )


def search_dataset(
    dataset_path: str,
    k: int = 5,
    index_path: str = "data/processed/bm25_index.json",
    save_directory: str = "data/output/search_results",
) -> None:
    """Retrieve relevant sources for every question in a dataset."""
    if k <= 0:
        print("Error: k must be greater than 0.")
        return

    try:
        dataset = load_dataset(dataset_path)
    except DatasetError as exc:
        print(f"Error: {exc}")
        return

    try:
        bm25_index = BM25Index.load(index_path)
    except FileNotFoundError:
        print(
            f"Error: index not found at '{index_path}'. "
            f"Run the index command first."
        )
        return
    except (json.JSONDecodeError, KeyError, TypeError, ValueError):
        print(f"Error: could not load a valid index from '{index_path}'.")
        return

    search_results = []

    for question in tqdm(
        dataset.rag_questions,
        desc="Searching questions",
        unit="question",
    ):
        chunks = bm25_index.search(question.question, k)

        sources = [
            MinimalSource(
                file_path=chunk.file_path,
                first_character_index=chunk.start,
                last_character_index=chunk.end,
            )
            for chunk in chunks
        ]

        search_results.append(
            MinimalSearchResults(
                question_id=question.question_id,
                question=question.question,
                retrieved_sources=sources,
            )
        )

    results = StudentSearchResults(
        search_results=search_results,
        k=k,
    )

    dataset_name = Path(dataset_path).stem
    output_path = Path(save_directory) / f"{dataset_name}.json"

    try:
        save_search_results(results, output_path)
    except DatasetError as exc:
        print(f"Error: {exc}")
        return

    print(f"Processed {len(search_results)} questions.")
    print(f"Search results saved to {output_path}")


def answer_dataset(
    student_search_results_path: str,
    save_directory: str = "data/output/search_results_and_answer",
    corpus_path: str = "data/raw",
    model_name: str = DEFAULT_MODEL_NAME,
    max_new_tokens: int = 256,
) -> None:
    """Generate answers for every question in saved search results."""
    if max_new_tokens <= 0:
        print("Error: max_new_tokens must be greater than 0.")
        return

    try:
        results = load_search_results(student_search_results_path)
    except DatasetError as exc:
        print(f"Error: {exc}")
        return

    try:
        tokenizer, model, device = load_model(model_name)
    except (OSError, ValueError, RuntimeError) as exc:
        print(f"Error: could not load model: {exc}")
        return

    answered_questions = []

    for result in tqdm(results.search_results, desc="Generating answers"):
        try:
            contexts = [
                extract_source_text(source, corpus_path)
                for source in result.retrieved_sources
            ]

            generated_answer = generate_answer(
                result.question,
                contexts,
                tokenizer,
                model,
                device,
                max_new_tokens,
            )

        except AnswerError as exc:
            print(f"\nError answering question {result.question_id}: {exc}")
            return
        except (OSError, ValueError, RuntimeError) as exc:
            print(f"\nError answering question {result.question_id}: {exc}")
            return

        answered_questions.append(
            MinimalAnswer(
                question_id=result.question_id,
                question=result.question,
                retrieved_sources=result.retrieved_sources,
                answer=generated_answer,
            )
        )

    answered_results = StudentSearchResultsAndAnswer(
        search_results=answered_questions,
        k=results.k,
    )

    dataset_name = Path(student_search_results_path).stem
    output_path = Path(save_directory) / f"{dataset_name}.json"

    try:
        save_search_results_and_answers(answered_results, output_path)
    except DatasetError as exc:
        print(f"Error: {exc}")
        return

    print(f"Processed {len(answered_questions)} questions.")
    print(f"Answers saved to {output_path}")


def evaluate(
    student_search_results_path: str,
    dataset_path: str,
) -> None:
    """Evaluate retrieval quality using recall@k."""
    try:
        results = load_search_results(student_search_results_path)
    except DatasetError as exc:
        print(f"Error: {exc}")
        return

    try:
        dataset = load_dataset(dataset_path)
    except DatasetError as exc:
        print(f"Error: {exc}")
        return

    reference_questions = {
        question.question_id: question
        for question in dataset.rag_questions
        if isinstance(question, AnsweredQuestion)
    }

    if not reference_questions:
        print("Error: dataset contains no answered questions.")
        return

    total_recall = 0.0
    evaluated_count = 0
    matched_count = 0

    for result in results.search_results:
        reference = reference_questions.get(result.question_id)

        if reference is None:
            continue

        recall = evaluate_retrieval(
            result.retrieved_sources,
            reference.sources,
        )

        total_recall += recall
        evaluated_count += 1

        if recall == 1.0:
            matched_count += 1

    if evaluated_count == 0:
        print("Error: no matching answered questions found.")
        return

    mean_recall = total_recall / evaluated_count

    print(f"Evaluated questions: {evaluated_count}")
    print(f"Questions with full recall: {matched_count}")
    print(f"Recall@{results.k}: {mean_recall:.4f}")
    print(f"Recall@{results.k} (%): {mean_recall * 100:.2f}%")


def main() -> None:
    """Run the command-line interface."""
    fire.Fire(
        {
            "index": index,
            "search": search,
            "answer": answer,
            "search_dataset": search_dataset,
            "answer_dataset": answer_dataset,
            "evaluate": evaluate,
        }
    )


if __name__ == "__main__":
    main()
