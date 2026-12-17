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
1. Ingest + chunk  (done; corpus pinned to FastAPI 0.167.0, release-notes.md excluded)
2. Embeddings + Chroma + BM25 hybrid search  (done: bge-small, hand-written BM25, RRF)
3. Cross-encoder reranking  (done; off by default, eval shows no gain for ~4x latency)
4. Retrieval eval: 60 labelled questions, Hit/Recall@k + MRR, bootstrap CIs, paired tests  (done)
4d. Ops: Prometheus metrics, /ask rate limit, JSON logs, latency benchmark  (done)
4e. Azure Container Apps Bicep + OIDC deploy workflow; CI compiles it  (done; never deployed by us yet)
4b. CI quality gate on eval baseline  (done: evals/retrieval_baseline.json, tolerance 0.034)
4c. Abstention: 16 unanswerable questions, similarity cutoff tuned on a held-out split  (done)
5. Answer generation with citations (Claude, structured output, validated citations)  (done)
6. Answer eval: faithfulness + answers-question (LLM judge), citation precision  (code done;
   needs a credentialed run: `python scripts/eval_answers.py`)
7. FastAPI service + UI, Dockerfile, GitHub Actions CI  (done)
8. Next: user-written hard questions (author field), then compare k/effort on answer quality

Retrieval choices (reranker on/off, models, k) are decided by eval numbers, not spot checks.

## Scope
Work only inside this folder unless asked otherwise.
