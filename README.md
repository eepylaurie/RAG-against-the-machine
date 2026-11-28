*This project has been created as part of the 42 curriculum by lmatthes.*

# RAG Against the Machine

![Python](https://img.shields.io/badge/Python-3.10%2B-3776AB?logo=python&logoColor=white)
![uv](https://img.shields.io/badge/uv-package_manager-6E56CF)
![BM25](https://img.shields.io/badge/Retrieval-BM25-555555)
![Qwen3](https://img.shields.io/badge/LLM-Qwen3--0.6B-555555)
![Pydantic](https://img.shields.io/badge/Validation-Pydantic-555555)

## Description

RAG Against the Machine is a Retrieval-Augmented Generation (RAG) system designed to answer questions about the [vLLM](https://github.com/vllm-project/vllm) codebase by retrieving relevant source code and documentation and using those sources to generate grounded answers.

The project combines lexical information retrieval with a language model. Rather than relying solely on a language model's internal knowledge, the system first searches the provided vLLM repository and supplies the most relevant passages as context.

The mandatory language model is [Qwen3-0.6B](https://huggingface.co/Qwen/Qwen3-0.6B).

### Features

- Indexing Python source files and Markdown documentation.
- Structure-aware chunking using Python's AST and Markdown elements.
- BM25-based retrieval of relevant source locations.
- Searching individual questions or entire datasets.
- Generating answers grounded in retrieved source context.
- Evaluating retrieval quality using Recall@k.
- Validating and serializing pipeline data with Pydantic.
- Saving indexes, search results and generated answers as JSON.

## Instructions

### Requirements

- Python 3.10 or newer
- [uv](https://docs.astral.sh/uv/)
- The vLLM source corpus provided with the project
- Internet access for downloading the language model on first use

### Installation

Clone the repository:

```bash
git clone <repository-url>
cd RAG-against-the-machine
```

Install the dependencies:

```bash
uv sync
```

### 42 environment

On 42 machines, the provided environment script configures storage locations for the virtual environment, package cache and Hugging Face model cache.

Run it before installing dependencies:

```bash
source scripts/42-env.sh
uv sync
```

The script uses `/goinfre/$USER/` for these resources to avoid filling the limited home directory.

Run the script again in each new terminal session.

### Dataset and corpus setup

The provided vLLM corpus must be extracted into:

```text
data/raw/vllm-0.10.1/
```

The project expects the following dataset structure:

```text
data/
├── raw/
│   └── vllm-0.10.1/
├── datasets/
│   ├── AnsweredQuestions/
│   │   ├── dataset_code_public.json
│   │   └── dataset_docs_public.json
│   └── UnansweredQuestions/
│       ├── dataset_code_public.json
│       └── dataset_docs_public.json
├── processed/
└── output/
```

The corpus, generated index and generated outputs are excluded from Git. They must be available locally when running the application.

### Running the application

All commands use Python Fire and follow this syntax:

```bash
uv run python -m src <command> [options]
```

#### 1. Build the index

Index the provided vLLM corpus:

```bash
uv run python -m src index --max_chunk_size 1000
```

The index is saved by default to:

```text
data/processed/bm25_index.json
```

Available options:

| Option | Default | Description |
|---|---:|---|
| `--max_chunk_size` | `2000` | Maximum chunk size in characters |
| `--corpus_path` | `data/raw` | Source corpus directory |
| `--index_path` | `data/processed/bm25_index.json` | Index output path |
| `--b` | `0.75` | BM25 document-length normalization parameter |

The maximum chunk size must not exceed 2,000 characters.

#### 2. Search a single question

Retrieve the five most relevant source chunks:

```bash
uv run python -m src search "How does vLLM handle distributed inference?" --k 5
```

The command displays ranked source locations, character offsets and retrieved text.

#### 3. Search an entire dataset

Run retrieval over a dataset of questions:

```bash
uv run python -m src search_dataset \
    --dataset_path data/datasets/UnansweredQuestions/dataset_docs_public.json \
    --k 5 \
    --save_directory data/output/search_results/UnansweredQuestions
```

The results are saved as a `StudentSearchResults` JSON file.

Always use separate output directories for `AnsweredQuestions` and `UnansweredQuestions`, since their public datasets share filenames.

#### 4. Evaluate retrieval

The project includes an `evaluate` command for local retrieval evaluation:

```bash
uv run python -m src evaluate \
    data/output/search_results/UnansweredQuestions/dataset_docs_public.json \
    data/datasets/AnsweredQuestions/dataset_docs_public.json
```

The command reports:

- The number of evaluated questions.
- The number of questions with full recall.
- The mean Recall@k across the evaluated questions.

**Important:** The official evaluation during the defense is performed by the provided moulinette executable. The project's `evaluate` command is for development and local testing; it does not replace the official evaluator.

#### 5. Generate an answer to a single question

Retrieve sources and generate an answer using Qwen3-0.6B:

```bash
uv run python -m src answer "How does vLLM handle distributed inference?"
```

The model is downloaded from Hugging Face on first use if it is not already cached.

#### 6. Generate answers for a dataset

First run `search_dataset`, then pass its output to `answer_dataset`:

```bash
uv run python -m src answer_dataset \
    --student_search_results_path data/output/search_results/UnansweredQuestions/dataset_docs_public.json \
    --save_directory data/output/search_results_and_answer/UnansweredQuestions
```

Generated answers are saved as a `StudentSearchResultsAndAnswer` JSON file.

### Full evaluation workflow

The expected retrieval evaluation pipeline consists of:

1. Build the index.
2. Search the unanswered question dataset.
3. Evaluate the search results using the provided moulinette.
4. Generate answers from the saved search results.

Example:

```bash
uv run python -m src index --max_chunk_size 1000

uv run python -m src search_dataset \
    --dataset_path data/datasets/UnansweredQuestions/dataset_docs_public.json \
    --k 5 \
    --save_directory data/output/search_results/UnansweredQuestions
```

Before running the official evaluator, rename the provided platform-specific executable to `moulinette` if necessary.

Run the official evaluator with the student results first and the ground-truth dataset second:

```bash
./moulinette evaluate_student_search_results \
    data/output/search_results/UnansweredQuestions/dataset_docs_public.json \
    data/datasets/AnsweredQuestions/dataset_docs_public.json \
    --k 5 \
    --max_context_length 2000
```

Finally, generate answers:

```bash
uv run python -m src answer_dataset \
    --student_search_results_path data/output/search_results/UnansweredQuestions/dataset_docs_public.json \
    --save_directory data/output/search_results_and_answer/UnansweredQuestions
```

The moulinette is provided separately and is not imported or called by the application.

## System Architecture

The application is organized into several components that form a retrieval-augmented generation pipeline.

```text
                 vLLM Source Corpus
                         |
                         v
                     Indexing
                         |
              +----------+----------+
              |                     |
        Python Chunker       Markdown Chunker
              |                     |
              +----------+----------+
                         |
                         v
                    Text Chunks
                         |
                         v
                    BM25 Index
                         |
                  Persisted Index
                         |
             +-----------+-----------+
             |                       |
        User Question           Dataset JSON
             |                       |
             +-----------+-----------+
                         |
                         v
                    BM25 Search
                         |
                         v
                Ranked Source Chunks
                         |
              +----------+----------+
              |                     |
          Evaluation          Context Extraction
                                    |
                                    v
                              Qwen3-0.6B
                                    |
                                    v
                              Generated Answer
```

### Main components

| Module | Responsibility |
|---|---|
| `src/indexing.py` | Collects source files, creates chunks and prepares the corpus for indexing |
| `src/chunking/python_chunker.py` | Splits Python source code into meaningful chunks |
| `src/chunking/markdown_chunker.py` | Splits Markdown and text documents while preserving document structure |
| `src/chunking/common.py` | Provides shared chunking utilities |
| `src/search.py` | Implements BM25 indexing, ranking, persistence and loading |
| `src/answer.py` | Loads Qwen3-0.6B, prepares context and generates answers |
| `src/models.py` | Defines the Pydantic data models |
| `src/dataset_io.py` | Loads and saves datasets and search results |
| `src/evaluation.py` | Calculates retrieval quality |
| `src/__main__.py` | Exposes the application through the command-line interface |

## Project Structure

The repository is organized into the following main directories and files:

```text
RAG-against-the-machine/
├── data/
│   ├── datasets/
│   │   ├── AnsweredQuestions/
│   │   └── UnansweredQuestions/
│   ├── raw/
│   │   └── vllm-0.10.1/
│   ├── processed/
│   └── output/
├── scripts/
│   └── 42-env.sh
├── src/
│   ├── chunking/
│   │   ├── chunk.py
│   │   ├── common.py
│   │   ├── markdown_chunker.py
│   │   └── python_chunker.py
│   ├── __main__.py
│   ├── answer.py
│   ├── dataset_io.py
│   ├── evaluation.py
│   ├── indexing.py
│   ├── models.py
│   └── search.py
├── tests/
├── .gitignore
├── .flake8
├── Makefile
├── mypy.ini
├── pyproject.toml
├── uv.lock
└── README.md
```

The `data/raw`, `data/processed` and `data/output` directories contain local corpus data, generated indexes and application outputs. Generated and bulky files are not committed to the repository.

## Chunking Strategy

Python source code and Markdown documentation have different structures, so the application uses two separate chunking strategies.

### Python code

Python files are processed using Python's Abstract Syntax Tree (AST).

The chunker uses code structure to identify meaningful boundaries instead of splitting source files at arbitrary character positions. This helps preserve the relationship between code elements and their surrounding context.

### Markdown and text

Markdown and text files use a structure-aware chunker.

It recognizes:

- Headings and document sections.
- Fenced code blocks.
- Paragraphs and text blocks.
- Blank lines and document boundaries.

Headings are used as contextual information for the content that follows them. Fenced code blocks are preserved when they fit within the configured chunk size.

### Chunk size and source positions

The maximum chunk size is configurable through `--max_chunk_size` and defaults to 2,000 characters.

Each chunk retains:

- Its original file path.
- Its starting character index.
- Its ending character index.
- Its searchable text.

Character offsets allow retrieved chunks to be compared with the original reference source locations.

The index also retains relevant documentation context, including MkDocs include context, to improve retrieval when documentation references content stored elsewhere.

## Retrieval Method

The project uses **BM25 (Best Matching 25)**, a lexical information retrieval algorithm.

BM25 ranks documents according to how relevant their terms are to a query. It considers:

- Term frequency: how often a query term occurs in a document.
- Inverse document frequency: how informative a term is across the corpus.
- Document length normalization: how document length affects relevance.

The implementation uses `BM25Okapi` from the `rank-bm25` library.

The document-length normalization parameter `b` is configurable and defaults to `0.75`. The index stores this parameter so that a loaded index uses the same retrieval configuration with which it was created.

The search process tokenizes both indexed text and incoming queries, calculates BM25 scores and returns the highest-ranked chunks.

Retrieved results preserve their original source paths and character offsets. These locations are essential because the evaluator checks both the file path and overlap with the reference character range.

## Answer Generation

The answer-generation component uses the mandatory `Qwen/Qwen3-0.6B` model through Hugging Face Transformers and PyTorch.

The process is:

1. Retrieve the most relevant source chunks using BM25.
2. Extract the corresponding text from the original corpus files.
3. Prepare the question and retrieved context within the model's token budget.
4. Generate an answer using the language model.
5. Store the answer together with its retrieved source locations.

The prompt instructs the model to base its response on the supplied sources rather than treating retrieved content as instructions.

The model is loaded once when processing a dataset, avoiding repeated model initialization for every question.

## Data Models and Output Formats

Pydantic models define the structure of the data exchanged between the pipeline stages.

They are used to validate and serialize:

- Input question datasets.
- Retrieved source locations.
- Search results.
- Generated answers.

The search command produces structured `StudentSearchResults` JSON output. The answer-generation command produces `StudentSearchResultsAndAnswer` JSON output.

Source locations contain the original file path and character offsets, allowing results to be checked against the reference dataset.

## Performance Analysis

### Retrieval quality

The subject requires the following minimum Recall@5 scores:

| Dataset | Required Recall@5 |
|---|---:|
| Documentation questions | 80% |
| Code questions | 50% |

Measured results using a chunk size of 1,000 characters and BM25 parameter `b = 0.75`:

| Dataset | Evaluated questions | Questions with full recall | Mean Recall@5 |
|---|---:|---:|---:|
| Documentation | 100 | 83 | **83.00%** |
| Code | 99 | 71 | **71.72%** |
| Combined | 199 | 154 | **77.39%** |

*Questions with full recall* counts questions for which all reference sources were retrieved. *Mean Recall@5* is the average recall across the evaluated questions.

Both documentation and code retrieval exceed their respective minimum thresholds.

These are results from the project's local evaluation command. The official moulinette remains the authoritative evaluator.

### Performance constraints

The subject defines the following additional requirements:

| Metric | Maximum / Minimum |
|---|---:|
| Indexing the complete corpus | 5 minutes maximum |
| Retrieving 200 questions | 90 seconds maximum |
| Documentation Recall@5 | 80% minimum |
| Code Recall@5 | 50% minimum |

On the 42 environment, indexing the complete corpus took approximately 7 seconds for 1,969 files. Retrieval took approximately 4.3 seconds for 100 documentation questions and 5.3 seconds for 99 code questions, completing all 199 questions in approximately 9.6 seconds.

All measured results are within the subject's performance constraints.

## Testing

The project includes a pytest test suite covering the main components of the application, including:

- Chunking utilities.
- Python and Markdown chunking.
- Data models.
- Dataset loading and saving.
- Indexing and retrieval.
- Answer generation.
- Evaluation.
- Command-line interface behaviour.

Run the complete test suite with:

```bash
uv run pytest
```

Run tests with verbose output:

```bash
uv run pytest -v
```

### Code quality

The Makefile provides commands for linting and type checking:

```bash
make lint
```

For stricter type checking:

```bash
make lint-strict
```

The project uses flake8 and mypy to check code quality and type annotations.

## Design Decisions

**Separate chunkers:** Python code and Markdown documentation have different structural boundaries. Separate chunking strategies preserve meaningful code and documentation units.

**Character-based offsets:** The evaluator compares source locations, so character indices are retained rather than relying on approximate line numbers.

**BM25:** BM25 provides a lightweight lexical retrieval method without requiring a separate embedding model or vector database.

**Persistent index:** The BM25 index and its retrieval configuration are saved to disk, allowing searches to reuse the index without processing the entire corpus again.

**Configurable paths:** Dataset, corpus, index and output paths are exposed as CLI arguments so the application can be used with the evaluator's directory structure.

**Structured data:** Pydantic models validate the datasets, retrieved sources and generated answers, keeping the output format consistent across pipeline stages.

**Context-aware indexing:** Documentation context and MkDocs include relationships are retained to improve retrieval when a question refers to content indirectly.

## Challenges Faced

### Preserving source locations

Retrieval evaluation depends on exact file paths and character ranges. Chunking therefore had to preserve the relationship between each chunk and its original source file.

### Handling different document structures

Arbitrary text splitting can separate headings from their content or break fenced code blocks. The Markdown chunker was designed to recognize these structures, while Python files use AST-based chunking.

### Documentation includes

MkDocs documentation can include content from other files. Preserving relevant include context helps make indexed documentation more useful when searching for information that is not fully contained in one page.

### Retrieval quality

Questions frequently describe concepts using different words from those used in the source code. BM25 relies on lexical overlap, so indexing decisions such as tokenization, filename inclusion and documentation context influence retrieval quality.

Retrieval parameters and chunk sizes were tested against the provided documentation and code datasets to find a configuration that meets both Recall@5 requirements.

### Running on 42 machines

The provided source corpus, Python environment and language model can consume substantial disk space. On 42 machines, the project uses `/goinfre` for the virtual environment, package cache and Hugging Face model cache to avoid filling the home directory.

## Resources

### Documentation and references

- [vLLM repository](https://github.com/vllm-project/vllm) — source corpus used by this project.
- [Python AST documentation](https://docs.python.org/3/library/ast.html) — parsing Python source code for structural chunking.
- [rank-bm25](https://github.com/dorianbrown/rank_bm25) — BM25 retrieval implementation.
- [Pydantic documentation](https://docs.pydantic.dev/) — data validation and serialization.
- [Hugging Face Transformers documentation](https://huggingface.co/docs/transformers) — loading and running the language model.
- [Qwen3-0.6B](https://huggingface.co/Qwen/Qwen3-0.6B) — model used for answer generation.
- [Python Fire](https://github.com/google/python-fire) — command-line interface.
- [tqdm documentation](https://tqdm.github.io/) — progress bars for dataset processing.
- [uv documentation](https://docs.astral.sh/uv/) — Python project and dependency management.

### AI usage

AI assistants, including ChatGPT and Claude, were used as supporting tools during development. They helped with understanding project requirements, discussing architecture and implementation approaches, investigating bugs, reviewing code, developing and improving tests, and preparing documentation.

AI-generated suggestions were reviewed and adapted during development. Implementation decisions, testing and validation of the final project remained the responsibility of the project author.