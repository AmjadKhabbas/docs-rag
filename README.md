# docs-rag

[![CI](https://github.com/AmjadKhabbas/docs-rag/actions/workflows/ci.yml/badge.svg)](https://github.com/AmjadKhabbas/docs-rag/actions/workflows/ci.yml)

Question answering over the [FastAPI documentation](https://fastapi.tiangolo.com/) with cited answers. Retrieval is written from first principles (no LangChain or LlamaIndex): structure-aware chunking, a hand-written BM25, dense embeddings and Reciprocal Rank Fusion. Every design choice is backed by an evaluation harness that reports confidence intervals, and CI fails the build if retrieval quality regresses.

```mermaid
flowchart LR
    subgraph Offline["Offline (build time)"]
        D[FastAPI docs<br/>pinned release] --> C[Structure-aware<br/>chunking]
        C --> B[(BM25 index<br/>hand-written)]
        C --> E[(Chroma<br/>bge-small vectors)]
    end
    subgraph Online["Online (per request)"]
        Q[Question] --> R{Hybrid retrieval<br/>BM25 + dense, RRF}
        B --> R
        E --> R
        R --> G{Similarity<br/>above cutoff?}
        G -- no --> A1[Abstain<br/>no LLM call]
        G -- yes --> L[Claude<br/>structured output]
        L --> V[Validate citations<br/>against sources]
        V --> A2[Cited answer]
    end
    subgraph Quality["Quality loop"]
        EV[76 labelled questions<br/>bootstrap CIs] --> GATE[CI gate:<br/>fail on regression]
    end
    R -.-> EV
```

**At a glance:** hand-written BM25 + dense hybrid retrieval · two-layer abstention · schema-validated, code-checked citations · retrieval eval with 95% bootstrap CIs and paired tests · CI that rebuilds the index and fails on quality regressions · Prometheus metrics, rate limiting, JSON logs · p50 18 ms retrieval · Azure Container Apps deployment as code (Bicep, OIDC deploy workflow).

## Quickstart

```powershell
python -m venv .venv
.\.venv\Scripts\python -m pip install -e ".[dev]"
.\.venv\Scripts\python scripts\ingest.py          # pinned FastAPI docs -> data/chunks.jsonl
.\.venv\Scripts\python scripts\build_index.py     # embeddings -> data/chroma
.\.venv\Scripts\python scripts\search.py "run code after returning a response"

# Cited answers need Anthropic credentials:
ant auth login                                     # or set ANTHROPIC_API_KEY
.\.venv\Scripts\python scripts\ask.py "How do I run code after returning a response?"
.\.venv\Scripts\uvicorn docs_rag.api.app:app       # http://127.0.0.1:8000
```

Docker (corpus, index and model weights are baked into the image, so it starts offline):

```bash
docker build -t docs-rag .
docker run -p 8000:8000 -e ANTHROPIC_API_KEY=... docs-rag
```

## API

| Method | Path | Purpose |
|---|---|---|
| `GET` | `/healthz` | Liveness |
| `GET` | `/readyz` | Readiness: models and index loaded; reports whether answers are enabled |
| `POST` | `/search` | `{"query", "k", "rerank"}` → ranked chunks with per-retriever ranks. No LLM. |
| `POST` | `/ask` | `{"question"}` → answer, citations (URL + section), abstention reason, latencies |
| `GET` | `/metrics` | Prometheus metrics (see [Operations](#operations)) |
| `GET` | `/` | Minimal page for trying `/ask` |

Requests are validated (length and range limits) and every response carries an `x-request-id`. Missing credentials are detected at startup: `/search` keeps working and `/ask` returns a clear 503. An upstream rate limit becomes a 503 with `Retry-After`, and any other upstream failure becomes a 502, never an unhandled 500. Repeated questions are answered from an LRU cache with a TTL (keyed on the normalised question, so case and spacing don't matter), skipping retrieval and the paid Claude call. Failures are never cached, and `/readyz` reports cache hits. `/ask` is rate limited per client (429 with an exact `Retry-After`), because each call spends LLM tokens.

## How it works

**Chunking** (`ingest/chunking.py`)
- Splits pages at Markdown headings and keeps the heading path. Code fences are respected, so a `#` comment never becomes a heading.
- Packs paragraphs and whole code blocks into chunks of up to 1,500 characters, with overlap at block boundaries.
- Prefixes each chunk with its breadcrumb (`[Path Parameters > Data validation]`). Both BM25 and the embedding model then know the topic even when the body never names it.
- Excludes the changelog, which was 46% of all chunks. It outranked the current docs while describing old behaviour.
- The corpus is pinned to FastAPI **0.167.0** (`config.FASTAPI_VERSION`). Pinning caught a real problem: upstream renamed `advanced/events.md` to `advanced/lifespan.md`, which had silently broken an eval label.

**Retrieval** (`retrieval/`)
- **BM25 from scratch**: a numpy inverted index with Lucene-style IDF. The tokenizer keeps identifiers whole (`response_model`) and also indexes their parts, so "response model" still matches.
- **Dense**: `BAAI/bge-small-en-v1.5` embeddings (query-only instruction prefix) in Chroma with cosine distance. The index is stamped with a fingerprint of the chunks and the model name. If the chunks change without a rebuild, the app refuses to start instead of silently returning stale ids.
- **Fusion**: RRF (k=60) over the top 50 from each retriever, with deterministic tie-breaking. Each hit keeps its rank and raw score in each retriever, which makes failures easy to diagnose and provides the abstention signal.
- **Reranker**: a cross-encoder (`ms-marco-MiniLM-L-6-v2`) is available but **off by default**, because the eval shows no gain for about 4x the latency (below).

**Answering** (`generation/`)
- The top 5 chunks go to Claude (`claude-opus-5-5`, adaptive thinking, effort set explicitly) as numbered `<source>` blocks. The system prompt is constant, and everything that varies goes in the user turn.
- The response is **schema-validated structured output** (`answerable`, `answer`, `cited_sources`), not free text to be parsed. Citation ids are checked against the sources actually sent. Invented ids are stripped from the text and logged, never shown.
- **Two layers of abstention.** A cheap retrieval gate declines before any LLM call when nothing in the docs is close. Then the model declines when the retrieved sources don't answer the question.
- On a safety decline, server-side fallbacks retry on another model within the same call. Contract tests run these calls through the real SDK against a mock HTTP transport. They check the request body (model, thinking, effort, output schema, no removed sampling parameters), response parsing, refusal handling and error typing, all without network access.

## Evaluation

### Retrieval: 60 labelled questions, 95% bootstrap CIs

`python scripts/eval_retrieval.py` scores four modes at page level. Questions are phrased the way developers ask them, often without the docs' vocabulary ("my frontend on another domain can't call my API" → CORS).

| Mode | Hit@1 | Hit@5 | Recall@5 | MRR [95% CI] | ms/query |
|---|---|---|---|---|---|
| BM25 | 0.667 | 0.950 | 0.917 | 0.782 [0.698, 0.860] | <1 |
| Dense (bge-small) | 0.700 | 0.917 | 0.883 | 0.796 [0.711, 0.875] | 19 |
| **Hybrid (RRF)** | **0.733** | **0.967** | **0.933** | **0.836** [0.760, 0.904] | 20 |
| Hybrid + cross-encoder | 0.667 | 0.950 | 0.917 | 0.795 [0.715, 0.868] | 74 |

*FastAPI 0.167.0 docs, measured 10 Dec 2026. Hit@k: share of questions with a correct page in the top k. Recall@k: share of each question's correct pages found (12 questions have two). MRR: mean reciprocal rank of the first correct page.*

**What the numbers do and don't show**
- Hybrid has the best point estimate on every metric. But on paired bootstrap tests (the same questions resampled for both systems), **no difference between modes is statistically significant at 60 questions**. For example, hybrid vs BM25 on MRR is +0.054 with 95% CI [−0.011, +0.119]. The honest claim is "hybrid is at least as good as either retriever alone, and fixes the two different failure modes": BM25 misses paraphrases and dense misses exact terms. Showing that it is *better* needs a larger question set.
- **The reranker is off** because it adds about 4x latency and has a lower point estimate. The general-purpose MS MARCO cross-encoder sometimes prefers a chunk that repeats the query's words over the page that answers it (CORS → security first steps).
- **Caveat:** the 60 questions were drafted with AI assistance and reviewed by the author, so absolute scores are optimistic. Each question records its author, and results can be broken down by author.

### Error analysis

`evals/error_analysis.md` sorts the 16 questions where hybrid misses rank 1 by cause:

| Cause | Count |
|---|---|
| Fusion demotes a retriever that was right (3 for BM25, 3 for dense) | 6 |
| A neighbouring page wins, both retrievers agree | 5 |
| A pointer page ("for X, read page Y") outranks its target | 2 |
| Label arguably too narrow | 2 |
| Vocabulary gap, both retrievers miss | 1 |

The even split in the first row is why weighting one retriever higher won't help. In 14 of the 16, the right page is still in the top 5 the answerer reads.

### Experiment: does a bigger embedding model help?

`python scripts/compare_embedders.py` swaps the embedder inside the full hybrid pipeline. Each model gets its own index, and each is compared to bge-small on the same questions.

| Embedder (in hybrid) | Hit@1 | Hit@5 | MRR | Change in MRR vs small [95% CI] | ms/query |
|---|---|---|---|---|---|
| **bge-small-en-v1.5** (384-d) | 0.733 | 0.967 | 0.836 | (baseline) | 16 |
| bge-base-en-v1.5 (768-d) | 0.717 | 0.983 | 0.829 | −0.007 [−0.046, +0.031] | 19 |
| bge-large-en-v1.5 (1024-d) | 0.717 | 0.967 | 0.827 | −0.009 [−0.057, +0.035] | 27 |

No gain from a model 3 or 10 times larger, so the smallest one stays. This matches the error analysis: most rank-1 misses come from fusion and neighbouring pages, not from weak embeddings.

### Experiment: would a stronger reranker fix the tie-breaks?

The largest bucket of rank-1 misses is fusion tie-breaks, which is a reranker's job on paper. `python scripts/compare_rerankers.py` reorders the same top-30 hybrid candidates with four cross-encoders:

| Reranker | Hit@1 | MRR | Change in MRR vs hybrid [95% CI] | Added ms/query |
|---|---|---|---|---|
| (none: hybrid) | **0.733** | **0.836** | (baseline) | 0 |
| ms-marco-MiniLM-L-6-v2 | 0.667 | 0.795 | −0.042 [−0.119, +0.037] | 58 |
| mxbai-rerank-base-v1 | 0.667 | 0.804 | −0.032 [−0.104, +0.036] | 185 |
| bge-reranker-v2-m3 | 0.633 | 0.783 | −0.053 [−0.130, +0.023] | 865 |
| bge-reranker-base | 0.600 | 0.747 | **−0.089 [−0.167, −0.009]** (significantly worse) | 268 |

Every reranker lowers Hit@1, and bge-reranker-base does significantly worse. These models judge a chunk on its own, so they reward chunks that restate the question (pointer pages, neighbouring pages). The fused ranks carry agreement between two retrievers, which they can't see. Reranking stays off, and this rules out the obvious next step from the error analysis.

### Abstention: 16 unanswerable questions

`python scripts/tune_cutoff.py` tunes the similarity cutoff on half the questions (stratified, fixed seed) and reports the other half.

| | Answerable kept | Unanswerable declined before the LLM |
|---|---|---|
| Tuning half | 97% | 25% |
| Held-out half | 93% | 38% |

The gate cheaply catches off-topic questions (bread, geography). In-domain unanswerable questions ("rate limit per IP", "Prometheus metrics", "deploy with Mangum") score **as similar to the docs as real questions do**, so similarity alone can't catch them, and the model's own `answerable` judgement handles those. This is why the system has two abstention layers.

### Answers: faithfulness and citations

`python scripts/eval_answers.py` runs the full pipeline on all 76 questions, then grades each answer.
- **Deterministic checks:** abstention correctness, citation precision and hit against the labelled pages, and invalid citation ids.
- **LLM judge (Claude):** faithfulness (every claim supported by the sources the answerer saw) and whether the answer addresses the question. The judge lists unsupported claims before its verdict, so each verdict can be checked by a person.

It shows the number of API calls and asks before spending anything. *Results are not published yet: they need a run with API credentials.*

### CI quality gate

CI rebuilds the corpus from the pinned release and the index from scratch, runs the retrieval eval, and **fails if Hit@5, Recall@5 or MRR drops more than two questions' worth (0.034) below `evals/retrieval_baseline.json`**. One question is within run-to-run noise; two is a regression. The same workflow runs ruff, mypy and the unit, API and SDK contract tests, and builds the Docker image.

## Operations

**Metrics** (`api/observability.py`, `GET /metrics`). Chosen so that each one answers a question an on-call engineer would actually ask:

| Metric | Answers |
|---|---|
| `docs_rag_http_requests_total{route,method,status}`, `..._request_duration_seconds{route}` | Traffic, errors, latency per route. Labelled by route *template*, so random URLs can't blow up cardinality. |
| `docs_rag_stage_duration_seconds{stage}` | Is it the index or the LLM? Retrieval and generation are timed separately. |
| `docs_rag_answers_total{outcome}` | `answered`, `abstain_low_similarity`, `abstain_model`, `error`. A jump in low-similarity abstentions means users ask about things the corpus lacks; a jump in model abstentions points at retrieval. |
| `docs_rag_invalid_citations_total` | Citations the model invented and the code dropped. Early warning for prompt or model regressions. |
| `docs_rag_llm_tokens_total{direction}`, `docs_rag_cache_events_total{result}` | Spend, and whether the cache is paying for itself. |
| `docs_rag_rate_limited_total` | Clients turned away by the limiter. |

**Rate limiting** (`api/ratelimit.py`). A token bucket per client on `/ask` (default 20/min, burst 5). Cache hits are served before the limiter, since they cost nothing. Behind a proxy, `DOCS_RAG_TRUST_FORWARDED_FOR=1` keys on the first `X-Forwarded-For` hop; it is off by default because clients could otherwise spoof the header. The limiter is in-process: with N replicas the effective limit is N times higher, which is acceptable for a spend guard. A strict global limit would need Redis.

**Logs.** `DOCS_RAG_LOG_FORMAT=json` writes one JSON object per line, with `request_id`, `route`, `status` and `duration_ms` as fields, so Log Analytics or Loki can query them directly.

**Latency** (`scripts/bench_latency.py`, results in `evals/benchmarks/search_latency.json`). `POST /search`, k=5, 300 requests per row, eval questions cycled. Ryzen 9 3950X, CPU only, one uvicorn worker, load generator on the same machine:

| Concurrent clients | p50 | p95 | p99 | Throughput |
|---|---|---|---|---|
| 1 | 18.4 ms | 21.1 ms | 23.9 ms | 53 req/s |
| 4 | 70.9 ms | 83.2 ms | 101.4 ms | 55 req/s |
| 16 | 280.0 ms | 291.9 ms | 298.5 ms | 57 req/s |

Throughput is flat while latency grows in proportion to concurrency. That is queueing: retrieval is CPU-bound and serialised per process (the models and the Chroma client are shared state), so a replica saturates at about 55 req/s. The deployment therefore scales out on concurrent requests rather than adding threads. With retrieval at ~18 ms, `/ask` latency is almost entirely the LLM call.

**Deployment** ([`infra/`](infra/README.md)). `infra/main.bicep` defines the Azure Container Apps stack: Log Analytics, a registry with the admin user disabled, a managed identity with AcrPull (no registry passwords), and the app with liveness, readiness and startup probes, scaling 1–3 replicas on concurrency. A manual GitHub Actions workflow signs in to Azure with OIDC (no stored cloud secret), builds the image server-side with ACR Tasks, deploys, and smoke-tests `/search`. CI compiles the Bicep on every push.

## Engineering notes

- **Testability**: retrieval, the LLM and the judge are injected behind small protocols. The tests drive the real HTTP layer and answer logic with fakes, so no models, index, network or API key are needed. Gate and cutoff logic live in the library (`eval/gate.py`, `eval/cutoff.py`) and are unit-tested; the scripts are thin.
- **Coverage**: 94 tests, 95% line coverage (CI fails below 85%). The dense index and hybrid fusion are tested against a real Chroma store with a deterministic toy embedder, so the staleness guard and persistence are exercised without downloading a model.
- **Reproducibility**: pinned corpus, a fingerprinted index, fixed bootstrap seeds, a seeded tuning/held-out split and deterministic RRF tie-breaking.
- **Configuration**: environment variables (`DOCS_RAG_ANSWER_MODEL`, `DOCS_RAG_ANSWER_EFFORT`, `DOCS_RAG_ANSWER_K`, `DOCS_RAG_MIN_SIMILARITY`, `DOCS_RAG_DATA_DIR`, `DOCS_RAG_FASTAPI_VERSION`, `DOCS_RAG_ASK_RATE_PER_MIN`, `DOCS_RAG_ASK_BURST`, `DOCS_RAG_TRUST_FORWARDED_FOR`, `DOCS_RAG_LOG_FORMAT`), with tuned values read from `evals/`.

## Limitations and next steps

- The eval set is too small to separate close systems. Next: more human-written hard questions (multi-page, no shared vocabulary), which also reduce the AI-drafted bias.
- Four off-the-shelf rerankers all made ranking worse, so the next retrieval experiment is resolving pointer pages to the sections they link to. It needs more pointer-page questions and a held-out check first, because only 2 of the current misses are of that kind.
- Answer-quality numbers are pending a credentialed run. Then compare `k` (3/5/8) and effort levels on faithfulness, with paired CIs.
- No streaming yet: `/ask` returns when the answer is complete. The answer cache and rate limiter are in-process; several replicas would need a shared store (Redis) keyed the same way.

## License

MIT. See [LICENSE](LICENSE).
