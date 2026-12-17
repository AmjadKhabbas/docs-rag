"""Cross-encoder reranking.

The bi-encoder and BM25 score the query and each chunk independently, which is fast
but coarse. A cross-encoder reads the query and the chunk together, so it can judge
relevance far more precisely, at the cost of one forward pass per pair. We therefore
run it only on the top candidates from hybrid retrieval.
"""

from __future__ import annotations

from collections.abc import Sequence
from dataclasses import replace
from functools import cached_property
from typing import Protocol

from docs_rag.config import RERANK_MODEL
from docs_rag.retrieval.hybrid import Hit


class PairScorer(Protocol):
    def predict(self, pairs: list[tuple[str, str]], **kwargs) -> Sequence[float]: ...


class Reranker:
    def __init__(self, model_name: str = RERANK_MODEL, scorer: PairScorer | None = None):
        self.model_name = model_name
        if scorer is not None:
            self.__dict__["model"] = scorer  # inject a scorer (tests) instead of loading one

    @cached_property
    def model(self) -> PairScorer:
        from sentence_transformers import CrossEncoder  # slow import, load lazily

        return CrossEncoder(self.model_name)

    def rerank(self, query: str, hits: Sequence[Hit], k: int | None = None) -> list[Hit]:
        """Return hits re-sorted by cross-encoder score (best first), truncated to k."""
        if not hits:
            return []
        scores = self.model.predict([(query, h.chunk.text) for h in hits], batch_size=32)
        reranked = [
            replace(h, score=float(s), ranks={**h.ranks, "hybrid": i})
            for i, (h, s) in enumerate(zip(hits, scores, strict=True), start=1)
        ]
        reranked.sort(key=lambda h: h.score, reverse=True)
        return reranked[:k] if k is not None else reranked
