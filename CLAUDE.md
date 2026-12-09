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
- `src/docs_rag/retrieval/` — bm25.py, dense.py (Chroma), hybrid.py (RRF), rerank.py, pipeline.py
- `scripts/` — CLI entry points
- `tests/` — pytest; run with `.venv\Scripts\python -m pytest`

## Roadmap
1. Ingest + chunk  (done; release-notes.md excluded, see config.EXCLUDED_DOCS)
2. Embeddings + Chroma + BM25 hybrid search  (done: bge-small, hand-written BM25, RRF)
3. Cross-encoder reranking  (done: ms-marco-MiniLM-L-6-v2 over top 30)
4. Retrieval eval: 60 labelled questions, recall@k + MRR across all four modes  (done: hybrid best, MRR 0.835; reranker not worth its latency)
4b. CI quality gate on eval baseline  <- current
5. Answer generation with citations (Claude)
6. Answer eval: faithfulness, citation accuracy (LLM judge)
7. FastAPI service + small UI, Dockerfile, GitHub Actions CI

Retrieval choices (reranker on/off, models, k) are decided by eval numbers, not spot checks.

## Scope
Work only inside this folder unless asked otherwise.
