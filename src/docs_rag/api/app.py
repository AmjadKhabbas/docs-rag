"""HTTP API: retrieval and cited answers over the FastAPI docs.

    uvicorn docs_rag.api.app:app            # or: docker run -p 8000:8000 docs-rag

Endpoints
    GET  /healthz   liveness: the process is up
    GET  /readyz    readiness: index loaded and consistent with the chunks
    POST /search    ranked chunks for a query (no LLM, no credentials needed)
    POST /ask       cited answer from Claude, or an explicit "not covered" answer
    GET  /          a minimal page for trying /ask in a browser

Design notes
- Models load once, in the lifespan hook, not per request. Endpoints are plain `def`
  so FastAPI runs them in its threadpool; retrieval (local models) is serialised with
  a lock, LLM calls are not.
- Dependencies are injected through `create_app(...)`, so tests run the real HTTP
  layer against fakes with no models, index or API key.
- Every response carries an `x-request-id`; every request is logged with its latency.
"""

from __future__ import annotations

import logging
import time
import uuid
from collections.abc import Callable
from contextlib import asynccontextmanager
from dataclasses import asdict
from pathlib import Path
from typing import Any

from fastapi import FastAPI, HTTPException, Request
from fastapi.responses import HTMLResponse
from pydantic import BaseModel, Field

from docs_rag.generation.answer import LLM, Answerer, MissingCredentialsError, Retrieves
from docs_rag.generation.cache import TTLCache, normalise
from docs_rag.retrieval.pipeline import LockedRetriever

log = logging.getLogger("docs_rag.api")
UI_PATH = Path(__file__).with_name("ui.html")


class SearchRequest(BaseModel):
    query: str = Field(min_length=1, max_length=500)
    k: int = Field(default=5, ge=1, le=20)
    rerank: bool = False


class SearchHit(BaseModel):
    chunk_id: str
    url: str
    section: str
    score: float
    ranks: dict[str, int]
    text: str


class AskRequest(BaseModel):
    question: str = Field(min_length=1, max_length=500)


class Citation(BaseModel):
    id: int
    url: str
    section: str


class AskResponse(BaseModel):
    answer: str
    answerable: bool
    citations: list[Citation]
    abstain_reason: str | None
    top_similarity: float | None
    retrieval_ms: float
    generation_ms: float
    model: str | None
    cached: bool = False


def _default_retriever() -> Retrieves:
    from docs_rag.retrieval.pipeline import Retriever

    return Retriever()


def _default_llm() -> LLM | None:
    """Claude if credentials resolve, else None (/ask then returns 503, /search still works)."""
    try:
        from docs_rag.generation.answer import ClaudeLLM

        return ClaudeLLM()
    except MissingCredentialsError as e:
        log.warning("answer generation disabled: %s", e)
        return None


def _upstream_error(e: Exception) -> HTTPException:
    """Map Anthropic failures (after the SDK's own retries) to honest HTTP statuses."""
    import anthropic

    if isinstance(e, anthropic.RateLimitError):
        log.warning("upstream rate limited")
        return HTTPException(503, "Answer service is busy; retry shortly.", {"Retry-After": "10"})
    if isinstance(e, anthropic.AuthenticationError | anthropic.PermissionDeniedError):
        log.error("upstream rejected credentials")
        return HTTPException(503, "Answer generation is misconfigured.")
    log.exception("answer failed")
    return HTTPException(502, f"Answer generation failed: {type(e).__name__}")


def create_app(
    retriever_factory: Callable[[], Retrieves] = _default_retriever,
    llm_factory: Callable[[], LLM | None] = _default_llm,
) -> FastAPI:
    state: dict[str, Any] = {}

    @asynccontextmanager
    async def lifespan(app: FastAPI):
        t0 = time.perf_counter()
        retriever = LockedRetriever(retriever_factory())
        retriever.search("warm-up", k=1)  # load models now, not on the first request
        llm = llm_factory()
        state["retriever"] = retriever
        state["answerer"] = Answerer(retriever, llm) if llm else None
        state["cache"] = TTLCache[AskResponse](max_items=512, ttl_s=3600)
        log.info(
            "ready in %.1fs (answers %s)",
            time.perf_counter() - t0,
            "enabled" if llm else "disabled",
        )
        yield
        state.clear()

    app = FastAPI(title="docs-rag", version="0.2.0", lifespan=lifespan)

    @app.middleware("http")
    async def request_context(request: Request, call_next):
        request_id = request.headers.get("x-request-id") or uuid.uuid4().hex[:12]
        t0 = time.perf_counter()
        response = await call_next(request)
        ms = (time.perf_counter() - t0) * 1000
        response.headers["x-request-id"] = request_id
        log.info(
            "%s %s %s %.0fms id=%s",
            request.method,
            request.url.path,
            response.status_code,
            ms,
            request_id,
        )
        return response

    @app.get("/healthz")
    def healthz() -> dict[str, str]:
        return {"status": "ok"}

    @app.get("/readyz")
    def readyz() -> dict[str, Any]:
        if "retriever" not in state:
            raise HTTPException(503, "starting")
        cache = state["cache"]
        return {
            "status": "ready",
            "answers_enabled": state["answerer"] is not None,
            "cache": {"size": len(cache), "hits": cache.hits, "misses": cache.misses},
        }

    @app.post("/search", response_model=list[SearchHit])
    def search(req: SearchRequest) -> list[SearchHit]:
        hits = state["retriever"].search(req.query, k=req.k, rerank=req.rerank)
        return [
            SearchHit(
                chunk_id=h.chunk.id,
                url=h.chunk.url,
                section=" > ".join(h.chunk.heading_path) or h.chunk.title,
                score=h.score,
                ranks=h.ranks,
                text=h.chunk.text,
            )
            for h in hits
        ]

    @app.post("/ask", response_model=AskResponse)
    def ask(req: AskRequest) -> AskResponse:
        answerer: Answerer | None = state.get("answerer")
        if answerer is None:
            raise HTTPException(
                503, "Answer generation is not configured (no Anthropic credentials)."
            )
        cache: TTLCache[AskResponse] = state["cache"]
        key = normalise(req.question)
        if (cached := cache.get(key)) is not None:
            return cached.model_copy(update={"cached": True})
        try:
            a = answerer.ask(req.question)
        except Exception as e:
            raise _upstream_error(e) from e
        response = AskResponse(
            answer=a.text,
            answerable=a.answerable,
            citations=[
                Citation(**{k: v for k, v in asdict(c).items() if k != "doc_path"})
                for c in a.citations
            ],
            abstain_reason=a.abstain_reason,
            top_similarity=a.top_similarity,
            retrieval_ms=round(a.retrieval_ms, 1),
            generation_ms=round(a.generation_ms, 1),
            model=a.model,
        )
        cache.put(key, response)
        return response

    @app.get("/", response_class=HTMLResponse, include_in_schema=False)
    def ui() -> str:
        return UI_PATH.read_text(encoding="utf-8")

    return app


logging.basicConfig(level=logging.INFO, format="%(asctime)s %(levelname)s %(name)s %(message)s")
app = create_app()
