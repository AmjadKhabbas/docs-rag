"""Metrics, rate limiting and structured logging, through the real HTTP layer."""

import json
import logging

import pytest
from fastapi.testclient import TestClient

from docs_rag.api.app import client_key, create_app
from docs_rag.api.logging_setup import JsonFormatter
from docs_rag.api.ratelimit import TokenBucketLimiter, retry_after_header
from docs_rag.generation.answer import ModelAnswer

from fakes import FakeLLM, FakeRetriever, make_hit

HITS = [make_hit("bg#0", "tutorial/background-tasks.md", "Use BackgroundTasks.", dense=0.82)]
ANSWER = ModelAnswer(answerable=True, answer="Use it [1] [7].", cited_sources=[1, 7])


class FakeClock:
    def __init__(self) -> None:
        self.t = 1000.0

    def __call__(self) -> float:
        return self.t


def make_client(llm=None, limiter=None) -> TestClient:
    app = create_app(
        retriever_factory=lambda: FakeRetriever(HITS),
        llm_factory=lambda: llm,
        limiter=limiter,
        use_default_limiter=False,
    )
    return TestClient(app)


def sample(text: str, name: str, **labels: str) -> float:
    """Value of one Prometheus sample in exposition text (0 if absent)."""
    want = ",".join(f'{k}="{v}"' for k, v in sorted(labels.items()))  # exposition sorts them
    prefix = f"{name}{{{want}}} " if labels else f"{name} "
    for line in text.splitlines():
        if line.startswith(prefix):
            return float(line.rsplit(" ", 1)[1])
    return 0.0


# --- metrics ----------------------------------------------------------------


def test_metrics_count_answers_tokens_cache_and_invalid_citations():
    with make_client(FakeLLM(ANSWER)) as c:
        c.post("/ask", json={"question": "background?"})
        c.post("/ask", json={"question": "background?"})  # cache hit
        text = c.get("/metrics").text
    assert sample(text, "docs_rag_answers_total", outcome="answered") == 1
    assert sample(text, "docs_rag_cache_events_total", result="hit") == 1
    assert sample(text, "docs_rag_cache_events_total", result="miss") == 1
    assert sample(text, "docs_rag_llm_tokens_total", direction="input") == 100
    assert sample(text, "docs_rag_invalid_citations_total") == 1  # [7] doesn't exist
    assert sample(text, "docs_rag_stage_duration_seconds_count", stage="generation") == 1


def test_metrics_label_routes_by_template_not_raw_path():
    with make_client() as c:
        c.post("/search", json={"query": "x"})
        c.get("/no/such/page")
        text = c.get("/metrics").text
    assert sample(
        text, "docs_rag_http_requests_total", route="/search", method="POST", status="200"
    )
    assert sample(
        text, "docs_rag_http_requests_total", route="unmatched", method="GET", status="404"
    )
    assert "/no/such/page" not in text


def test_low_similarity_abstention_is_counted_by_reason():
    weak = [make_hit("x#0", "tutorial/x.md", dense=0.05)]
    app = create_app(
        retriever_factory=lambda: FakeRetriever(weak),
        llm_factory=lambda: FakeLLM(ANSWER),
        use_default_limiter=False,
    )
    with TestClient(app) as c:
        c.post("/ask", json={"question": "how do I bake bread?"})
        text = c.get("/metrics").text
    assert sample(text, "docs_rag_answers_total", outcome="abstain_low_similarity") == 1


def test_upstream_errors_are_counted():
    with make_client(FakeLLM(RuntimeError("boom"))) as c:
        c.post("/ask", json={"question": "q"})
        text = c.get("/metrics").text
    assert sample(text, "docs_rag_answers_total", outcome="error") == 1


def test_apps_do_not_share_metrics():
    with make_client(FakeLLM(ANSWER)) as a:
        a.post("/ask", json={"question": "q"})
    with make_client() as b:
        text = b.get("/metrics").text
    assert sample(text, "docs_rag_answers_total", outcome="answered") == 0


# --- rate limiting ----------------------------------------------------------


def test_bucket_allows_burst_then_refills_at_rate():
    clock = FakeClock()
    lim = TokenBucketLimiter(rate_per_min=6, burst=2, clock=clock)  # one token per 10 s
    assert lim.acquire("a") == 0 and lim.acquire("a") == 0
    assert lim.acquire("a") == pytest.approx(10.0)
    assert lim.acquire("b") == 0  # buckets are per client
    clock.t += 5
    assert lim.acquire("a") == pytest.approx(5.0)
    clock.t += 5
    assert lim.acquire("a") == 0


def test_bucket_never_exceeds_burst_after_long_idle():
    clock = FakeClock()
    lim = TokenBucketLimiter(rate_per_min=60, burst=3, clock=clock)
    clock.t += 3600
    assert [lim.acquire("a") == 0 for _ in range(4)] == [True, True, True, False]


def test_idle_buckets_are_pruned_to_bound_memory():
    clock = FakeClock()
    lim = TokenBucketLimiter(rate_per_min=60, burst=1, clock=clock, max_clients=2)
    lim.acquire("a")
    lim.acquire("b")
    clock.t += 5  # both buckets have refilled: nothing to remember
    lim.acquire("c")
    assert len(lim) == 1


def test_invalid_limiter_config_rejected():
    with pytest.raises(ValueError):
        TokenBucketLimiter(rate_per_min=0, burst=1)


def test_retry_after_rounds_up_to_whole_seconds():
    assert retry_after_header(0.2) == "1" and retry_after_header(9.01) == "10"


def test_ask_returns_429_with_retry_after_and_counts_it():
    lim = TokenBucketLimiter(rate_per_min=1, burst=1, clock=FakeClock())
    with make_client(FakeLLM(ANSWER), limiter=lim) as c:
        assert c.post("/ask", json={"question": "one"}).status_code == 200
        r = c.post("/ask", json={"question": "two"})
        text = c.get("/metrics").text
    assert r.status_code == 429 and r.headers["retry-after"] == "60"
    assert sample(text, "docs_rag_rate_limited_total") == 1


def test_cache_hits_bypass_the_limiter():
    lim = TokenBucketLimiter(rate_per_min=1, burst=1, clock=FakeClock())
    with make_client(FakeLLM(ANSWER), limiter=lim) as c:
        assert c.post("/ask", json={"question": "same"}).status_code == 200
        assert c.post("/ask", json={"question": "same"}).status_code == 200


def test_search_is_not_rate_limited():
    lim = TokenBucketLimiter(rate_per_min=1, burst=1, clock=FakeClock())
    with make_client(limiter=lim) as c:
        assert all(c.post("/search", json={"query": "x"}).status_code == 200 for _ in range(5))


def test_forwarded_for_only_trusted_when_configured():
    from starlette.requests import Request

    scope = {
        "type": "http",
        "headers": [(b"x-forwarded-for", b"203.0.113.9, 10.0.0.1")],
        "client": ("10.0.0.1", 1234),
    }
    req = Request(scope)
    assert client_key(req, trust_forwarded_for=False) == "10.0.0.1"
    assert client_key(req, trust_forwarded_for=True) == "203.0.113.9"


# --- structured logging -----------------------------------------------------


def test_json_formatter_emits_extra_fields_at_top_level():
    record = logging.LogRecord("docs_rag.api", logging.INFO, "f.py", 1, "POST /ask", None, None)
    record.request_id = "abc"
    record.duration_ms = 12.5
    line = json.loads(JsonFormatter().format(record))
    assert line["message"] == "POST /ask" and line["level"] == "INFO"
    assert line["request_id"] == "abc" and line["duration_ms"] == 12.5
    assert "ts" in line and "args" not in line
