from pathlib import Path

from src.chunking.markdown_chunker import chunk_markdown


CORPUS_DIR = Path("data/raw/vllm-0.10.1")
MAX_CHUNK_SIZE = 2000
SUPPORTED_EXTENSIONS = {".md", ".txt"}


def main() -> None:
    files = sorted(
        path
        for path in CORPUS_DIR.rglob("*")
        if path.is_file() and path.suffix.lower() in SUPPORTED_EXTENSIONS
    )

    total_chunks = 0

    for path in files:
        text = path.read_text(encoding="utf-8")
        spans = chunk_markdown(text, MAX_CHUNK_SIZE)

        for start, end in spans:
            assert (
                0 <= start < end <= len(text)
            ), f"Invalid span in {path}: {(start, end)}"
            assert (
                end - start <= MAX_CHUNK_SIZE
            ), f"Oversized chunk in {path}: {end - start} characters"
            assert text[
                start:end
            ].strip(), f"Blank chunk in {path}: {(start, end)}"

        total_chunks += len(spans)

    print(f"Files processed: {len(files)}")
    print(f"Chunks generated: {total_chunks}")
    print("Markdown corpus smoke test passed.")


if __name__ == "__main__":
    main()
