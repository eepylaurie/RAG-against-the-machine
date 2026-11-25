from pathlib import Path

from src.indexing import collect_chunks


def test_collect_chunks_adds_mkdocs_include_context(tmp_path: Path) -> None:
    docs = tmp_path / "docs"
    docs.mkdir()

    parent = docs / "gpu.md"
    parent.write_text(
        "### Build wheel from source\n\n"
        '=== "NVIDIA CUDA"\n\n'
        '    --8<-- "docs/cuda.inc.md:build-wheel"\n',
        encoding="utf-8",
    )

    included = docs / "cuda.inc.md"
    included.write_text(
        "# --8<-- [start:build-wheel]\n"
        "#### Full build (with compilation)\n\n"
        "Run the CUDA build command.\n"
        "# --8<-- [end:build-wheel]\n",
        encoding="utf-8",
    )

    chunks = collect_chunks(tmp_path, max_chunk_size=1000)
    cuda_chunks = [
        chunk for chunk in chunks if chunk.file_path.endswith("cuda.inc.md")
    ]

    assert cuda_chunks
    assert all(
        "Build wheel from source" in chunk.search_context
        for chunk in cuda_chunks
    )
    assert all("NVIDIA CUDA" in chunk.search_context for chunk in cuda_chunks)
    assert all(
        "Run the CUDA build command." in chunk.text for chunk in cuda_chunks
    )


def test_collect_chunks_excludes_mkdocs_include_directives(
    tmp_path: Path
) -> None:
    docs = tmp_path / "docs"
    docs.mkdir()

    parent = docs / "gpu.md"
    content = (
        "# GPU\n\n"
        "Select your GPU type.\n\n"
        '=== "NVIDIA CUDA"\n\n'
        '    --8<-- "docs/cuda.inc.md:installation"\n'
    )
    parent.write_text(content, encoding="utf-8")

    chunks = collect_chunks(tmp_path, max_chunk_size=2000)
    gpu_chunks = [
        chunk for chunk in chunks if chunk.file_path.endswith("gpu.md")
    ]

    assert gpu_chunks
    assert all(
        chunk.text == content[chunk.start:chunk.end] for chunk in gpu_chunks
    )
