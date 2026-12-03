"""Embed every chunk and (re)build the Chroma collection in data/chroma.

Usage:
    python scripts/build_index.py
"""

from __future__ import annotations

import time

from docs_rag.config import CHUNKS_PATH, EMBED_MODEL
from docs_rag.ingest.chunking import read_jsonl
from docs_rag.retrieval.dense import DenseIndex


def main() -> None:
    chunks = read_jsonl(CHUNKS_PATH)
    print(f"Embedding {len(chunks)} chunks with {EMBED_MODEL}...")
    start = time.perf_counter()
    index = DenseIndex()
    index.build(chunks)
    print(f"Indexed {index.count()} chunks in {time.perf_counter() - start:.1f}s")


if __name__ == "__main__":
    main()
