"""Download the FastAPI docs and write chunks to data/chunks.jsonl.

Usage:
    python scripts/ingest.py              # download (if needed) + chunk
    python scripts/ingest.py --refresh    # force re-download
"""

from __future__ import annotations

import argparse
import statistics

from docs_rag.config import CHUNKS_PATH, RAW_DOCS_DIR
from docs_rag.ingest.chunking import chunk_directory, write_jsonl
from docs_rag.ingest.download import download_fastapi_docs


def main() -> None:
    parser = argparse.ArgumentParser()
    parser.add_argument("--refresh", action="store_true", help="re-download the docs")
    args = parser.parse_args()

    if args.refresh or not any(RAW_DOCS_DIR.rglob("*.md")):
        print("Downloading FastAPI docs...")
        n = download_fastapi_docs()
        print(f"  wrote {n} markdown files to {RAW_DOCS_DIR}")

    chunks = chunk_directory(RAW_DOCS_DIR)
    write_jsonl(chunks, CHUNKS_PATH)

    sizes = [len(c.text) for c in chunks]
    docs = len({c.doc_path for c in chunks})
    print(f"Chunked {docs} docs into {len(chunks)} chunks -> {CHUNKS_PATH}")
    print(
        f"  chars/chunk: median {statistics.median(sizes):.0f}, "
        f"p95 {sorted(sizes)[int(len(sizes) * 0.95)]}, max {max(sizes)}"
    )


if __name__ == "__main__":
    main()
