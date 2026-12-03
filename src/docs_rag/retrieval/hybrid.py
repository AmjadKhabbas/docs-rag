"""Hybrid retrieval: BM25 + dense, fused with Reciprocal Rank Fusion.

RRF uses only ranks, so it needs no score normalisation between BM25 (unbounded)
and cosine similarity (bounded):  rrf(d) = sum over retrievers r of 1 / (k + rank_r(d)).
"""

from __future__ import annotations

from collections.abc import Sequence
from dataclasses import dataclass, field

from docs_rag.config import CHUNKS_PATH, RRF_K
from docs_rag.ingest.chunking import Chunk, read_jsonl
from docs_rag.retrieval.bm25 import BM25
from docs_rag.retrieval.dense import DenseIndex


def reciprocal_rank_fusion(
    rankings: Sequence[Sequence[str]], k: int = RRF_K
) -> list[tuple[str, float]]:
    """Fuse ranked id lists (best first). Returns (id, fused score), best first."""
    scores: dict[str, float] = {}
    for ranking in rankings:
        for rank, doc_id in enumerate(ranking, start=1):
            scores[doc_id] = scores.get(doc_id, 0.0) + 1.0 / (k + rank)
    return sorted(scores.items(), key=lambda kv: kv[1], reverse=True)


@dataclass
class Hit:
    chunk: Chunk
    score: float
    ranks: dict[str, int] = field(default_factory=dict)  # retriever name -> 1-based rank


class HybridRetriever:
    def __init__(self, chunks: Sequence[Chunk] | None = None, dense: DenseIndex | None = None):
        self.chunks = list(chunks) if chunks is not None else read_jsonl(CHUNKS_PATH)
        self.by_id = {c.id: c for c in self.chunks}
        self.bm25 = BM25([c.text for c in self.chunks])
        self.dense = dense or DenseIndex()

    def search_bm25(self, query: str, k: int) -> list[str]:
        return [self.chunks[i].id for i, _ in self.bm25.search(query, k)]

    def search_dense(self, query: str, k: int) -> list[str]:
        return [cid for cid, _ in self.dense.search(query, k) if cid in self.by_id]

    def search(self, query: str, k: int = 10, candidates: int = 50) -> list[Hit]:
        rankings = {
            "bm25": self.search_bm25(query, candidates),
            "dense": self.search_dense(query, candidates),
        }
        fused = reciprocal_rank_fusion(list(rankings.values()))[:k]
        hits = []
        for cid, score in fused:
            ranks = {name: r.index(cid) + 1 for name, r in rankings.items() if cid in r}
            hits.append(Hit(chunk=self.by_id[cid], score=score, ranks=ranks))
        return hits
