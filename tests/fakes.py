"""Test doubles shared across tests: no models, no index, no network."""

from __future__ import annotations

from docs_rag.generation.answer import ModelAnswer, Usage
from docs_rag.ingest.chunking import Chunk
from docs_rag.retrieval.hybrid import Hit


def make_hit(cid: str, doc_path: str, text: str = "text", dense: float = 0.8) -> Hit:
    chunk = Chunk(
        id=cid,
        doc_path=doc_path,
        url=f"https://fastapi.tiangolo.com/{doc_path.removesuffix('.md')}/",
        title=doc_path,
        heading_path=[doc_path.removesuffix(".md").title()],
        text=f"[{doc_path}]\n{text}",
    )
    return Hit(chunk=chunk, score=0.03, ranks={"bm25": 1, "dense": 1}, signals={"dense": dense})


class FakeRetriever:
    def __init__(self, hits: list[Hit]) -> None:
        self.hits = hits
        self.calls: list[str] = []

    def search(self, query: str, k: int = 5, rerank: bool = False) -> list[Hit]:
        self.calls.append(query)
        return self.hits[:k]


class FakeLLM:
    model = "fake-model"

    def __init__(self, reply: ModelAnswer | Exception) -> None:
        self.reply = reply
        self.prompts: list[tuple[str, str]] = []

    def answer(self, system: str, user: str) -> tuple[ModelAnswer, Usage]:
        self.prompts.append((system, user))
        if isinstance(self.reply, Exception):
            raise self.reply
        return self.reply, Usage(input_tokens=100, output_tokens=20)
