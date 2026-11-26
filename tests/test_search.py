import json

from pathlib import Path

from src.chunking import Chunk
from src.search import BM25Index


def test_search_uses_search_context() -> None:
    chunks = [
        Chunk(
            file_path="cuda.inc.md",
            start=0,
            end=19,
            text="uv pip install -e .",
            search_context="Build wheel from source NVIDIA CUDA",
        ),
        Chunk(
            file_path="xpu.inc.md",
            start=0,
            end=19,
            text="uv pip install -e .",
            search_context="Build wheel from source Intel XPU",
        ),
        Chunk(
            file_path="other.md",
            start=0,
            end=9,
            text="unrelated",
        ),
    ]

    results = BM25Index(chunks).search(
        "How do I build a wheel from source for NVIDIA CUDA?",
        k=1,
    )

    assert results == [chunks[0]]


def test_search_uses_filename() -> None:
    chunks = [
        Chunk(
            file_path="mamba_mixer2.py",
            start=0,
            end=20,
            text="class implementation",
        ),
        Chunk(
            file_path="other_module.py",
            start=0,
            end=20,
            text="class implementation",
        ),
        Chunk(
            file_path="unrelated.py",
            start=0,
            end=20,
            text="class implementation",
        ),
    ]

    results = BM25Index(chunks).search("mamba_mixer2", k=1)

    assert results == [chunks[0]]


def test_search_context_is_preserved_when_saving_and_loading(
    tmp_path: Path,
) -> None:
    chunk = Chunk(
        file_path="cuda.inc.md",
        start=0,
        end=19,
        text="uv pip install -e .",
        search_context="Build wheel from source NVIDIA CUDA",
    )
    index = BM25Index([chunk])
    path = tmp_path / "index.json"

    index.save(path)
    loaded = BM25Index.load(path)

    assert loaded.chunks[0] == chunk
    assert loaded.chunks[0].search_context == chunk.search_context


def test_load_supports_indexes_without_search_context(tmp_path: Path) -> None:
    path = tmp_path / "old-index.json"
    path.write_text(
        json.dumps(
            {
                "chunks": [
                    {
                        "file_path": "cuda.inc.md",
                        "start": 0,
                        "end": 3,
                        "text": "abc",
                    }
                ]
            }
        ),
        encoding="utf-8",
    )

    loaded = BM25Index.load(path)

    assert loaded.chunks[0].search_context == ""
    assert loaded.b == 0.75


def test_search_ignores_mkdocs_include_directives() -> None:
    parent_text = (
        "Build wheel from source\n"
        '=== "NVIDIA CUDA"\n'
        '--8<-- "docs/cuda.inc.md:build-wheel-from-source"'
    )
    cuda_text = "Full build with compilation. Run uv pip install -e ."
    other_text = "Unrelated documentation about networking."

    chunks = [
        Chunk(
            file_path="gpu.md",
            start=0,
            end=len(parent_text),
            text=parent_text,
        ),
        Chunk(
            file_path="cuda.inc.md",
            start=0,
            end=len(cuda_text),
            text=cuda_text,
            search_context="Build wheel from source NVIDIA CUDA",
        ),
        Chunk(
            file_path="other.md",
            start=0,
            end=len(other_text),
            text=other_text,
        ),
    ]

    results = BM25Index(chunks).search(
        "Build wheel from source NVIDIA CUDA",
        k=1,
    )

    assert results == [chunks[1]]


def test_bm25_uses_custom_b_parameter() -> None:
    chunk = Chunk(
        file_path="example.md",
        start=0,
        end=12,
        text="example text",
    )

    index = BM25Index([chunk], b=0.5)

    assert index.b == 0.5


def test_bm25_parameter_is_preserved_when_saving_and_loading(
    tmp_path: Path,
) -> None:
    chunk = Chunk(
        file_path="example.md",
        start=0,
        end=12,
        text="example text",
    )
    index = BM25Index([chunk], b=0.5)
    path = tmp_path / "index.json"

    index.save(path)
    loaded = BM25Index.load(path)

    assert loaded.b == 0.5
