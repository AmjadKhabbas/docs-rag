"""The full retrieval pipeline: hybrid candidates, then optional cross-encoder rerank.

Reranking is off by default: on the eval set it adds ~5x latency without improving
Hit@k or MRR (see README, "Retrieval evaluation"). It stays one flag away so the
comparison can be re-run when the corpus, questions or reranker model change.
"""

from __future__ import annotations

import threading

from docs_rag.config import RERANK_BY_DEFAULT, RERANK_CANDIDATES
from docs_rag.retrieval.hybrid import Hit, HybridRetriever
from docs_rag.retrieval.rerank import Reranker


class Retriever:
    def __init__(
        self,
        hybrid: HybridRetriever | None = None,
        reranker: Reranker | None = None,
        rerank_candidates: int = RERANK_CANDIDATES,
    ) -> None:
        self.hybrid = hybrid or HybridRetriever()
        self.reranker = reranker or Reranker()
        self.rerank_candidates = rerank_candidates

    def search(self, query: str, k: int = 5, rerank: bool = RERANK_BY_DEFAULT) -> list[Hit]:
        if not rerank:
            return self.hybrid.search(query, k=k)
        candidates = self.hybrid.search(query, k=max(k, self.rerank_candidates))
        return self.reranker.rerank(query, candidates, k=k)


class LockedRetriever:
    """Serialise searches. The local models and Chroma client are shared, mutable state;
    callers that run requests in threads (the API, the answer eval) wrap the retriever
    in this so LLM calls can run concurrently while retrieval does not."""

    def __init__(self, retriever) -> None:
        self._retriever = retriever
        self._lock = threading.Lock()

    def search(self, query: str, k: int = 5, rerank: bool = RERANK_BY_DEFAULT) -> list[Hit]:
        with self._lock:
            return self._retriever.search(query, k=k, rerank=rerank)
