# docs-rag

Question answering over the [FastAPI documentation](https://fastapi.tiangolo.com/), with cited answers. The retrieval pipeline is written from first principles (no LangChain or LlamaIndex) and measured with an evaluation harness.

> Work in progress. See the roadmap below.

## Pipeline

```
FastAPI docs (Markdown) -> structure-aware chunking -> hybrid retrieval (BM25 + embeddings)
    -> cross-encoder rerank -> Claude answers with citations -> eval harness
```

## Quickstart

```powershell
python -m venv .venv
.\.venv\Scripts\python -m pip install -e ".[dev]"
.\.venv\Scripts\python scripts\ingest.py   # downloads docs, writes data/chunks.jsonl
.\.venv\Scripts\python -m pytest
```

## Design notes

**Chunking** (`src/docs_rag/ingest/chunking.py`)
- Splits at Markdown headings and keeps the full heading path. Fenced code blocks are respected, so a `#` comment never becomes a heading.
- Packs paragraphs and code blocks into chunks of at most 1,500 characters, with block-level overlap so text isn't cut mid-sentence.
- Prefixes each chunk with its heading breadcrumb (`[Path Parameters > Data validation]`). Both BM25 and the embedding model then see the chunk's topic, even when the body never names it.
- Current corpus: 159 docs, 2,351 chunks, median 531 characters.

## Roadmap

- [x] Ingestion + chunking
- [ ] Embeddings + vector store + BM25 hybrid search
- [ ] Cross-encoder reranking
- [ ] Answer generation with citations (Claude)
- [ ] Eval harness: recall@k, MRR, faithfulness
- [ ] API + UI, Docker, CI
