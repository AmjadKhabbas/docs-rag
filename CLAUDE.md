# docs-rag

Portfolio RAG project: Q&A over the FastAPI documentation with cited answers.
Target audience: AI/ML engineer hiring managers, so retrieval quality and evals matter most.

## Decisions
- Core pipeline (chunking, retrieval, hybrid search, reranking, evals) is written by hand. No LangChain/LlamaIndex.
- Generation: Claude via the `anthropic` SDK, model `claude-opus-5-5`.
- Embeddings: local open-source model (sentence-transformers), added in Phase 2.
- Corpus: `docs/en/docs/**/*.md` from the fastapi/fastapi GitHub repo, downloaded to `data/raw/`.

## Layout
- `src/docs_rag/ingest/` — download + chunking
- `src/docs_rag/retrieval/` — bm25.py, dense.py (Chroma), hybrid.py (RRF)
- `scripts/` — CLI entry points
- `tests/` — pytest; run with `.venv\Scripts\python -m pytest`

## Roadmap
1. Ingest + chunk  (done)
2. Embeddings + vector store (Chroma) + BM25 hybrid search  (done: bge-small, hand-written BM25, RRF)
3. Reranking (cross-encoder)  ← current
4. Answer generation with citations (Claude)
5. Eval harness: recall@k, MRR, faithfulness (LLM judge)
6. FastAPI service + small UI, Dockerfile, GitHub Actions CI

## Scope
Work only inside this folder unless asked otherwise.
