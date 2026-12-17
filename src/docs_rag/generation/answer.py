"""Answer generation: retrieve, decide whether to answer, then ask Claude for a cited answer.

Two layers of abstention:
1. Retrieval gate (cheap, before any LLM call): if the best dense cosine similarity is
   below `min_similarity`, nothing in the docs is close to the question, so we abstain
   without spending tokens. The threshold is tuned on labelled answerable/unanswerable
   questions (scripts/tune_cutoff.py), not guessed.
2. Model judgement: the model returns `answerable=false` when the retrieved sources
   don't actually answer the question.

Citations come back as structured output and are validated against the sources that
were actually sent; ids the model invents are dropped and reported, never shown.
"""

from __future__ import annotations

import logging
import re
import time
from collections.abc import Sequence
from dataclasses import dataclass, field, replace
from typing import Literal, Protocol, cast

from pydantic import BaseModel, Field

from docs_rag.config import ANSWER_EFFORT, ANSWER_K, ANSWER_MODEL, MIN_DENSE_SIMILARITY
from docs_rag.generation.prompt import SYSTEM_PROMPT, build_user_message, format_sources
from docs_rag.retrieval.hybrid import Hit

log = logging.getLogger(__name__)

Effort = Literal["low", "medium", "high", "xhigh", "max"]

CITATION_RE = re.compile(r"\[(\d+(?:\s*,\s*\d+)*)\]")


class ModelAnswer(BaseModel):
    """The structured output Claude must return."""

    answerable: bool = Field(description="False if the sources don't contain the answer.")
    answer: str = Field(description="The answer, with [n] citations after supported claims.")
    cited_sources: list[int] = Field(description="Every source id cited in the answer.")


@dataclass
class Usage:
    input_tokens: int = 0
    output_tokens: int = 0


class LLM(Protocol):
    """Anything that turns (system, user) into a ModelAnswer. Lets tests run without the API."""

    model: str

    def answer(self, system: str, user: str) -> tuple[ModelAnswer, Usage]: ...


class MissingCredentialsError(RuntimeError):
    pass


def has_credentials(client) -> bool:
    """True if the SDK client resolved an API key, bearer token or credential provider."""
    return any(getattr(client, a, None) for a in ("api_key", "auth_token", "credentials"))


class ClaudeLLM:
    """Claude via the Anthropic SDK, with schema-validated structured output."""

    def __init__(self, model: str = ANSWER_MODEL, effort: str = ANSWER_EFFORT, client=None):
        import anthropic  # imported here so the retrieval-only paths don't need it

        self.model = model
        self.effort = cast(Effort, effort)
        # The zero-arg client reads ANTHROPIC_API_KEY, ANTHROPIC_AUTH_TOKEN or an
        # `ant auth login` profile. Fail at construction, not on the first request.
        self.client = client or anthropic.Anthropic()
        if not has_credentials(self.client):
            raise MissingCredentialsError(
                "No Anthropic credentials: run `ant auth login` or set ANTHROPIC_API_KEY."
            )

    def answer(self, system: str, user: str) -> tuple[ModelAnswer, Usage]:
        response = self.client.beta.messages.parse(
            model=self.model,
            max_tokens=16000,
            system=system,
            messages=[{"role": "user", "content": user}],
            thinking={"type": "adaptive"},
            output_config={"effort": self.effort},
            output_format=ModelAnswer,
            # On a safety decline, the API retries on a fallback model in the same call.
            betas=["server-side-fallback-2026-07-01"],
            fallbacks="default",
        )
        usage = Usage(response.usage.input_tokens, response.usage.output_tokens)
        if response.stop_reason == "refusal" or response.parsed_output is None:
            log.warning(
                "no parsed answer (stop_reason=%s, request_id=%s)",
                response.stop_reason,
                getattr(response, "_request_id", None),
            )
            return ModelAnswer(answerable=False, answer="", cited_sources=[]), usage
        return response.parsed_output, usage


@dataclass
class Source:
    id: int
    doc_path: str
    url: str
    section: str


@dataclass
class Answer:
    question: str
    text: str
    answerable: bool
    citations: list[Source]  # the sources actually cited, in id order
    sources: list[Source]  # everything that was shown to the model
    abstain_reason: str | None = None  # "low_similarity" | "model" | None
    invalid_citations: list[int] = field(default_factory=list)
    top_similarity: float | None = None
    retrieval_ms: float = 0.0
    generation_ms: float = 0.0
    usage: Usage = field(default_factory=Usage)
    model: str | None = None
    sources_text: str = ""  # the exact <sources> block shown to the model


NO_ANSWER_TEXT = "The FastAPI documentation I have doesn't cover this question."


class Retrieves(Protocol):
    def search(self, query: str, k: int = ..., rerank: bool = ...) -> list[Hit]: ...


def _source(n: int, hit: Hit) -> Source:
    c = hit.chunk
    return Source(id=n, doc_path=c.doc_path, url=c.url, section=" > ".join(c.heading_path))


def validate_citations(answer: ModelAnswer, n_sources: int) -> tuple[str, list[int], list[int]]:
    """Return (cleaned text, valid cited ids, invalid ids).

    The set of cited ids is the union of the structured list and the [n] markers in the
    text, so a marker the model forgot to list still counts. Markers pointing at
    sources that don't exist are removed from the text.
    """
    in_text = {int(n) for group in CITATION_RE.findall(answer.answer) for n in group.split(",")}
    claimed = set(answer.cited_sources) | in_text
    valid = sorted(n for n in claimed if 1 <= n <= n_sources)
    invalid = sorted(claimed - set(valid))

    def keep_valid(m: re.Match[str]) -> str:
        ids = [n for n in (int(x) for x in m.group(1).split(",")) if 1 <= n <= n_sources]
        return f"[{', '.join(map(str, ids))}]" if ids else ""

    text = CITATION_RE.sub(keep_valid, answer.answer) if invalid else answer.answer
    return text.strip(), valid, invalid


def top_dense_similarity(hits: Sequence[Hit]) -> float | None:
    sims = [h.signals["dense"] for h in hits if "dense" in h.signals]
    return max(sims) if sims else None


class Answerer:
    def __init__(
        self,
        retriever: Retrieves,
        llm: LLM,
        k: int = ANSWER_K,
        min_similarity: float | None = MIN_DENSE_SIMILARITY,
    ) -> None:
        self.retriever = retriever
        self.llm = llm
        self.k = k
        self.min_similarity = min_similarity

    def ask(self, question: str) -> Answer:
        t0 = time.perf_counter()
        hits = self.retriever.search(question, k=self.k)
        retrieval_ms = (time.perf_counter() - t0) * 1000
        sources = [_source(n, h) for n, h in enumerate(hits, start=1)]
        top_sim = top_dense_similarity(hits)

        # Start from an abstention; the LLM path fills in the rest with `replace`.
        result = Answer(
            question=question,
            text=NO_ANSWER_TEXT,
            answerable=False,
            citations=[],
            sources=sources,
            abstain_reason="low_similarity",
            top_similarity=top_sim,
            retrieval_ms=retrieval_ms,
            model=self.llm.model,
            sources_text=format_sources(hits),
        )
        below_cutoff = self.min_similarity is not None and (
            top_sim is None or top_sim < self.min_similarity
        )
        if not hits or below_cutoff:
            return result

        t1 = time.perf_counter()
        raw, usage = self.llm.answer(SYSTEM_PROMPT, build_user_message(question, hits))
        generation_ms = (time.perf_counter() - t1) * 1000

        text, valid, invalid = validate_citations(raw, len(hits))
        if invalid:
            log.warning("dropped invalid citations %s for %r", invalid, question)
        by_id = {s.id: s for s in sources}
        answerable = raw.answerable and bool(text)
        return replace(
            result,
            text=text or NO_ANSWER_TEXT,
            answerable=answerable,
            citations=[by_id[n] for n in valid] if answerable else [],
            abstain_reason=None if answerable else "model",
            invalid_citations=invalid,
            generation_ms=generation_ms,
            usage=usage,
        )
