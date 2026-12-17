"""Prometheus metrics for the service.

What is measured, and why each one matters for a RAG service in production:

- `docs_rag_http_requests_total` / `docs_rag_http_request_duration_seconds`:
  traffic, errors and latency per route (the RED method).
- `docs_rag_stage_duration_seconds{stage}`: retrieval vs generation time. End-to-end
  latency alone can't tell a slow index from a slow LLM.
- `docs_rag_answers_total{outcome}`: answered, abstained (and why), or failed. A jump
  in `abstain_low_similarity` means users are asking things the corpus doesn't cover,
  or the index is broken; a jump in `abstain_model` points at retrieval quality.
- `docs_rag_invalid_citations_total`: citations the model made up and we dropped.
  Should stay near zero; a rise is an early warning of prompt or model regressions.
- `docs_rag_llm_tokens_total{direction}`: spend.
- `docs_rag_cache_events_total{result}`: whether the answer cache is earning its memory.
- `docs_rag_rate_limited_total`: requests turned away by the /ask limiter.

Each app gets its own registry, so tests (which build many apps) never collide on
metric names, and `/metrics` exposes only this app's series.
"""

from __future__ import annotations

from prometheus_client import CollectorRegistry, Counter, Histogram, generate_latest
from prometheus_client.exposition import CONTENT_TYPE_LATEST

__all__ = ["CONTENT_TYPE_LATEST", "Metrics"]

# Retrieval is ~10-100 ms on CPU; generation is seconds. One bucket set covers both.
LATENCY_BUCKETS = (0.005, 0.01, 0.025, 0.05, 0.1, 0.25, 0.5, 1, 2.5, 5, 10, 30, 60)


class Metrics:
    def __init__(self) -> None:
        self.registry = CollectorRegistry()
        r = self.registry
        self.requests = Counter(
            "docs_rag_http_requests_total",
            "HTTP requests by route, method and status code.",
            ["route", "method", "status"],
            registry=r,
        )
        self.request_seconds = Histogram(
            "docs_rag_http_request_duration_seconds",
            "End-to-end HTTP latency by route.",
            ["route"],
            buckets=LATENCY_BUCKETS,
            registry=r,
        )
        self.stage_seconds = Histogram(
            "docs_rag_stage_duration_seconds",
            "Time spent in each pipeline stage.",
            ["stage"],
            buckets=LATENCY_BUCKETS,
            registry=r,
        )
        self.answers = Counter(
            "docs_rag_answers_total",
            "Outcome of /ask: answered, abstain_low_similarity, abstain_model or error.",
            ["outcome"],
            registry=r,
        )
        self.invalid_citations = Counter(
            "docs_rag_invalid_citations_total",
            "Citation ids returned by the model that matched no retrieved source.",
            registry=r,
        )
        self.tokens = Counter(
            "docs_rag_llm_tokens_total",
            "LLM tokens used, by direction.",
            ["direction"],
            registry=r,
        )
        self.cache = Counter(
            "docs_rag_cache_events_total",
            "Answer cache lookups by result.",
            ["result"],
            registry=r,
        )
        self.rate_limited = Counter(
            "docs_rag_rate_limited_total",
            "Requests rejected by the /ask rate limiter.",
            registry=r,
        )

    def render(self) -> bytes:
        return generate_latest(self.registry)
