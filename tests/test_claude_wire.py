"""Contract tests for the Claude calls, run through the real SDK against a mock transport.

These catch what fakes can't: a parameter the SDK rejects client-side, a malformed
request body, or a response the structured-output parser can't read. No network or
credentials are used.
"""

from __future__ import annotations

import json

import anthropic
import httpx2
import pytest

from docs_rag.eval.judge import ClaudeJudge
from docs_rag.generation.answer import ClaudeLLM


def _client(payload: dict, captured: list[dict]) -> anthropic.Anthropic:
    def handler(request: httpx2.Request) -> httpx2.Response:
        captured.append(
            {
                "url": str(request.url),
                "headers": dict(request.headers),
                "body": json.loads(request.content),
            }
        )
        message = {
            "id": "msg_test",
            "type": "message",
            "role": "assistant",
            "model": "claude-opus-5-5",
            "content": [{"type": "text", "text": json.dumps(payload)}],
            "stop_reason": "end_turn",
            "stop_sequence": None,
            "usage": {"input_tokens": 321, "output_tokens": 45},
        }
        return httpx2.Response(200, json=message)

    return anthropic.Anthropic(
        api_key="test-key",
        http_client=httpx2.Client(transport=httpx2.MockTransport(handler)),
        max_retries=0,
    )


def test_answer_request_shape_and_parsing():
    captured: list[dict] = []
    payload = {"answerable": True, "answer": "Use it [1].", "cited_sources": [1]}
    llm = ClaudeLLM(client=_client(payload, captured))
    answer, usage = llm.answer("system prompt", "<sources>...</sources>")

    assert answer.answerable and answer.cited_sources == [1]
    assert (usage.input_tokens, usage.output_tokens) == (321, 45)

    req = captured[0]
    body = req["body"]
    assert req["url"].split("?")[0].endswith("/v1/messages")
    assert "server-side-fallback-2026-07-01" in req["headers"]["anthropic-beta"]
    assert body["model"] == "claude-opus-5-5"
    assert body["system"] == "system prompt"
    assert body["thinking"] == {"type": "adaptive"}
    assert body["fallbacks"] == "default"
    assert body["output_config"]["effort"] == "medium"
    schema = body["output_config"]["format"]["schema"]
    assert set(schema["required"]) == {"answerable", "answer", "cited_sources"}
    for banned in ("temperature", "top_p", "top_k", "budget_tokens"):
        assert banned not in body


def test_refusal_becomes_a_declined_answer():
    captured: list[dict] = []

    def handler(request: httpx2.Request) -> httpx2.Response:
        captured.append({})
        return httpx2.Response(
            200,
            json={
                "id": "msg_test",
                "type": "message",
                "role": "assistant",
                "model": "claude-opus-5-5",
                "content": [],
                "stop_reason": "refusal",
                "stop_sequence": None,
                "usage": {"input_tokens": 10, "output_tokens": 0},
            },
        )

    client = anthropic.Anthropic(
        api_key="k", http_client=httpx2.Client(transport=httpx2.MockTransport(handler))
    )
    answer, _ = ClaudeLLM(client=client).answer("s", "u")
    assert not answer.answerable and answer.cited_sources == []


def test_judge_request_and_verdict():
    captured: list[dict] = []
    payload = {"unsupported_claims": ["made up"], "faithful": False, "answers_question": True}
    verdict = ClaudeJudge(client=_client(payload, captured)).grade("q", "<sources/>", "a")
    assert not verdict.faithful and verdict.unsupported_claims == ["made up"]
    assert "<answer>a</answer>" in captured[0]["body"]["messages"][0]["content"]


@pytest.mark.parametrize("status", [401, 429, 500])
def test_api_errors_raise_typed_sdk_exceptions(status):
    def handler(request: httpx2.Request) -> httpx2.Response:
        return httpx2.Response(
            status, json={"type": "error", "error": {"type": "x", "message": "m"}}
        )

    client = anthropic.Anthropic(
        api_key="k",
        http_client=httpx2.Client(transport=httpx2.MockTransport(handler)),
        max_retries=0,
    )
    with pytest.raises(anthropic.APIStatusError) as exc:
        ClaudeLLM(client=client).answer("s", "u")
    assert exc.value.status_code == status
