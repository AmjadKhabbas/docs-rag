# docs-rag

[![CI](https://github.com/AmjadKhabbas/docs-rag/actions/workflows/ci.yml/badge.svg)](https://github.com/AmjadKhabbas/docs-rag/actions/workflows/ci.yml)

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
.\.venv\Scripts\python scripts\ingest.py        # downloads docs, writes data/chunks.jsonl
.\.venv\Scripts\python scripts\build_index.py   # embeds chunks into data/chroma
.\.venv\Scripts\python scripts\search.py "run code after returning a response"
.\.venv\Scripts\python scripts\search.py --no-rerank "CORS allow origins"   # hybrid only
.\.venv\Scripts\python -m pytest
```

## Design notes

**Chunking** (`src/docs_rag/ingest/chunking.py`)
- Splits at Markdown headings and keeps the full heading path. Fenced code blocks are respected, so a `#` comment never becomes a heading.
- Packs paragraphs and code blocks into chunks of at most 1,500 characters, with block-level overlap so text isn't cut mid-sentence.
- Prefixes each chunk with its heading breadcrumb (`[Path Parameters > Data validation]`). Both BM25 and the embedding model then see the chunk's topic, even when the body never names it.
- Excludes the changelog (`release-notes.md`). It was 46% of all chunks, and because it is dense with feature names it outranked the current docs, especially after reranking, while describing behaviour from older versions.
- Current corpus: 157 docs, 1,266 chunks, median 512 characters.

**Hybrid retrieval** (`src/docs_rag/retrieval/`)
- **BM25, written from scratch** (`bm25.py`): numpy inverted index, Okapi scoring with Lucene-style IDF. The tokenizer keeps identifiers whole (`response_model`, `HTTPException`) and also indexes their parts, so "response model" still matches.
- **Dense** (`dense.py`): `BAAI/bge-small-en-v1.5` embeddings (384-d, normalised; query-only instruction prefix) in a persistent Chroma collection with cosine distance. Embeddings are computed explicitly, not by Chroma, so the same model runs at index and query time. Indexing 1,266 chunks takes about 20 seconds on a GPU.
- **Fusion** (`hybrid.py`): Reciprocal Rank Fusion (k=60) over the top 50 from each retriever. RRF uses ranks only, so unbounded BM25 scores and cosine similarities need no normalisation. Each hit records its rank in each retriever, which makes failures easy to diagnose.

**Reranking** (`src/docs_rag/retrieval/rerank.py`, `pipeline.py`)
- The top 30 fused candidates are rescored by a cross-encoder (`cross-encoder/ms-marco-MiniLM-L-6-v2`), which reads the query and chunk together instead of comparing two independent vectors.
- `--no-rerank` skips it, so the two stages can be compared directly. Whether reranking earns its latency on this corpus is decided by the eval harness, not by spot checks.

## Roadmap

- [x] Ingestion + chunking
- [x] Embeddings + vector store + BM25 hybrid search
- [x] Cross-encoder reranking
- [ ] Retrieval eval harness: labelled question set, recall@k, MRR (BM25 vs dense vs hybrid vs reranked)
- [ ] Answer generation with citations (Claude)
- [ ] Answer eval: faithfulness and citation accuracy (LLM judge)
- [ ] API + UI, Docker, CI

## License

MIT. See [LICENSE](LICENSE).
