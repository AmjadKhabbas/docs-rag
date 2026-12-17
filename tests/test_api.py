import pytest
from fastapi.testclient import TestClient

from docs_rag.api.app import create_app
from docs_rag.generation.answer import ModelAnswer

from fakes import FakeLLM, FakeRetriever, make_hit

HITS = [make_hit("bg#0", "tutorial/background-tasks.md", "Use BackgroundTasks.", dense=0.82)]


def client(llm=None) -> TestClient:
    app = create_app(retriever_factory=lambda: FakeRetriever(HITS), llm_factory=lambda: llm)
    return TestClient(app)


def test_health_and_ready():
    with client() as c:
        assert c.get("/healthz").json() == {"status": "ok"}
        r = c.get("/readyz")
        assert r.status_code == 200 and r.json()["answers_enabled"] is False


def test_search_returns_hits_and_request_id():
    with client() as c:
        r = c.post("/search", json={"query": "background", "k": 3}, headers={"x-request-id": "abc"})
    assert r.status_code == 200
    assert r.headers["x-request-id"] == "abc"
    hit = r.json()[0]
    assert hit["chunk_id"] == "bg#0"
    assert hit["url"] == "https://fastapi.tiangolo.com/tutorial/background-tasks/"


@pytest.mark.parametrize(
    "body", [{"query": ""}, {"query": "x" * 501}, {"query": "ok", "k": 0}, {"query": "ok", "k": 21}]
)
def test_search_validates_input(body):
    with client() as c:
        assert c.post("/search", json=body).status_code == 422


def test_ask_without_llm_is_503_not_500():
    with client() as c:
        r = c.post("/ask", json={"question": "anything"})
    assert r.status_code == 503


def test_ask_returns_cited_answer():
    llm = FakeLLM(ModelAnswer(answerable=True, answer="Use it [1].", cited_sources=[1]))
    with client(llm) as c:
        r = c.post("/ask", json={"question": "run code after response?"})
    body = r.json()
    assert r.status_code == 200
    assert body["answerable"] and body["answer"] == "Use it [1]."
    assert body["citations"] == [
        {
            "id": 1,
            "url": "https://fastapi.tiangolo.com/tutorial/background-tasks/",
            "section": "Tutorial/Background-Tasks",
        }
    ]


def test_upstream_failure_is_502():
    with client(FakeLLM(RuntimeError("boom"))) as c:
        r = c.post("/ask", json={"question": "q"})
    assert r.status_code == 502 and "RuntimeError" in r.json()["detail"]


def test_ui_served():
    with client() as c:
        r = c.get("/")
    assert r.status_code == 200 and "Ask the FastAPI docs" in r.text


def test_rate_limit_maps_to_503_with_retry_after():
    import anthropic
    import httpx

    resp = httpx.Response(429, request=httpx.Request("POST", "https://api.anthropic.com"))
    err = anthropic.RateLimitError("slow down", response=resp, body=None)
    with client(FakeLLM(err)) as c:
        r = c.post("/ask", json={"question": "q"})
    assert r.status_code == 503 and r.headers["retry-after"] == "10"


def test_missing_credentials_detected_at_construction():
    from docs_rag.generation.answer import ClaudeLLM, MissingCredentialsError

    class NoCreds:
        api_key = auth_token = credentials = None

    with pytest.raises(MissingCredentialsError):
        ClaudeLLM(client=NoCreds())


def test_repeated_question_served_from_cache():
    llm = FakeLLM(ModelAnswer(answerable=True, answer="Use it [1].", cited_sources=[1]))
    with client(llm) as c:
        first = c.post("/ask", json={"question": "How do I add CORS?"}).json()
        second = c.post("/ask", json={"question": "  how do i add cors? "}).json()
        stats = c.get("/readyz").json()["cache"]
    assert len(llm.prompts) == 1
    assert first["cached"] is False and second["cached"] is True
    assert second["answer"] == first["answer"]
    assert stats["hits"] == 1


def test_failures_are_not_cached():
    llm = FakeLLM(RuntimeError("boom"))
    with client(llm) as c:
        assert c.post("/ask", json={"question": "q"}).status_code == 502
        llm.reply = ModelAnswer(answerable=True, answer="ok [1].", cited_sources=[1])
        assert c.post("/ask", json={"question": "q"}).json()["answer"] == "ok [1]."
