"""The full retrieval pipeline: hybrid candidates, then optional cross-encoder rerank."""

from __future__ import annotations

from docs_rag.config import RERANK_CANDIDATES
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

    def search(self, query: str, k: int = 5, rerank: bool = True) -> list[Hit]:
        if not rerank:
            return self.hybrid.search(query, k=k)
        candidates = self.hybrid.search(query, k=max(k, self.rerank_candidates))
        return self.reranker.rerank(query, candidates, k=k)
