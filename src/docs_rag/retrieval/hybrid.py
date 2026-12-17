"""Hybrid retrieval: BM25 + dense, fused with Reciprocal Rank Fusion.

RRF uses only ranks, so it needs no score normalisation between BM25 (unbounded)
and cosine similarity (bounded):  rrf(d) = sum over retrievers r of 1 / (k + rank_r(d)).

Each hit keeps its rank *and* raw score in every retriever. Ranks explain failures;
the raw dense cosine is the signal the answerer uses to decide whether the docs cover
a question at all (RRF scores are rank-based, so they can't do that).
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
    """Fuse ranked id lists (best first). Returns (id, fused score), best first.

    Ties are broken by id so results are deterministic across runs.
    """
    scores: dict[str, float] = {}
    for ranking in rankings:
        for rank, doc_id in enumerate(ranking, start=1):
            scores[doc_id] = scores.get(doc_id, 0.0) + 1.0 / (k + rank)
    return sorted(scores.items(), key=lambda kv: (-kv[1], kv[0]))


@dataclass
class Hit:
    chunk: Chunk
    score: float
    ranks: dict[str, int] = field(default_factory=dict)  # retriever name -> 1-based rank
    signals: dict[str, float] = field(default_factory=dict)  # retriever name -> raw score


class HybridRetriever:
    def __init__(self, chunks: Sequence[Chunk] | None = None, dense: DenseIndex | None = None):
        self.chunks = list(chunks) if chunks is not None else read_jsonl(CHUNKS_PATH)
        self.by_id = {c.id: c for c in self.chunks}
        self.bm25 = BM25([c.text for c in self.chunks])
        if dense is None:
            dense = DenseIndex()
            dense.check_fresh(self.chunks)  # injected indexes (tests) are trusted
        self.dense = dense

    def scored_bm25(self, query: str, k: int) -> list[tuple[str, float]]:
        return [(self.chunks[i].id, s) for i, s in self.bm25.search(query, k)]

    def scored_dense(self, query: str, k: int) -> list[tuple[str, float]]:
        return [(cid, s) for cid, s in self.dense.search(query, k) if cid in self.by_id]

    def search_bm25(self, query: str, k: int) -> list[str]:
        return [cid for cid, _ in self.scored_bm25(query, k)]

    def search_dense(self, query: str, k: int) -> list[str]:
        return [cid for cid, _ in self.scored_dense(query, k)]

    def search(self, query: str, k: int = 10, candidates: int = 50) -> list[Hit]:
        scored = {
            "bm25": self.scored_bm25(query, candidates),
            "dense": self.scored_dense(query, candidates),
        }
        rank_of = {
            name: {cid: r for r, (cid, _) in enumerate(pairs, start=1)}
            for name, pairs in scored.items()
        }
        score_of = {name: dict(pairs) for name, pairs in scored.items()}
        fused = reciprocal_rank_fusion([[cid for cid, _ in p] for p in scored.values()])[:k]
        return [
            Hit(
                chunk=self.by_id[cid],
                score=score,
                ranks={n: r[cid] for n, r in rank_of.items() if cid in r},
                signals={n: s[cid] for n, s in score_of.items() if cid in s},
            )
            for cid, score in fused
        ]
