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
- `--no-rerank` skips it, so the two stages can be compared directly. Whether reranking earns its latency on this corpus is decided by the eval harness, not by spot checks (see results below).

## Retrieval evaluation

`scripts/eval_retrieval.py` scores each retrieval mode on 60 labelled questions (`evals/questions.jsonl`). Each question is phrased the way a developer would ask it, often without the doc's own vocabulary ("my frontend on another domain can't call my API" → CORS), and is labelled with the doc page(s) that answer it. Results are scored at page level after de-duplicating chunks.

| Mode | Hit@1 | Hit@3 | Hit@5 | Recall@5 | Recall@10 | MRR | ms/query |
|---|---|---|---|---|---|---|---|
| BM25 | 0.650 | 0.900 | 0.950 | 0.917 | 0.950 | 0.777 | <1 |
| Dense (bge-small) | 0.700 | 0.900 | 0.917 | 0.883 | 0.933 | 0.798 | 14 |
| **Hybrid (RRF)** | **0.733** | 0.917 | **0.967** | **0.933** | **0.967** | **0.835** | 15 |
| Hybrid + cross-encoder | 0.683 | **0.933** | 0.950 | 0.917 | **0.967** | 0.806 | 76 |

- **Hit@k**: share of questions with at least one correct page in the top k.
- **Recall@k**: share of each question's correct pages found in the top k, averaged (stricter for the 12 questions with two correct pages).
- **MRR**: mean of 1 / rank of the first correct page.

*Measured locally, 10 Dec 2026. Reproduce with `python scripts/eval_retrieval.py --failures`.*

**What the numbers say**
- **Hybrid beats either retriever alone.** BM25 and dense miss different questions: BM25 fails on paraphrases ("token check on every route"), dense fails on exact-term questions ("Pydantic model", "Flask"). RRF fusion recovers most of both.
- **The reranker doesn't earn its cost here.** It adds about 5x latency and scores no better (Hit@1 and MRR are slightly lower, a gap of a few questions that the confidence intervals still need to confirm). The general-purpose MS MARCO cross-encoder sometimes prefers a chunk that mentions the query's words over the page that answers it (CORS → security first steps). A reranker tuned on technical docs, or a larger one, may change this; the harness makes that a measurement rather than a guess.
- **Caveat:** the 60 questions are AI-drafted, reviewed by the author, so absolute scores are optimistic. Each question records its author in `questions.jsonl`. All 60 are answerable; questions with no answer in the docs would be scored separately, not counted in these metrics. Confidence intervals are not computed yet, so small differences between modes (one or two questions) are not established.

## Roadmap

- [x] Ingestion + chunking
- [x] Embeddings + vector store + BM25 hybrid search
- [x] Cross-encoder reranking
- [x] Retrieval eval harness: 60 labelled questions, recall@k, MRR, latency (BM25 vs dense vs hybrid vs reranked)
- [ ] CI quality gate: fail the build if Recall@5 or MRR drops below the committed baseline
- [ ] Answer generation with citations (Claude)
- [ ] Answer eval: faithfulness and citation accuracy (LLM judge)
- [ ] API + UI, Docker, CI

## License

MIT. See [LICENSE](LICENSE).
