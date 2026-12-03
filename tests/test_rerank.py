from docs_rag.ingest.chunking import Chunk
from docs_rag.retrieval.hybrid import Hit
from docs_rag.retrieval.rerank import Reranker


class KeywordScorer:
    """Stand-in for a cross-encoder: scores a pair by keyword overlap."""

    def predict(self, pairs, **kwargs):
        return [sum(w in text.lower() for w in query.lower().split()) for query, text in pairs]


def _hit(cid: str, text: str, score: float) -> Hit:
    chunk = Chunk(id=cid, doc_path="x.md", url="u", title="t", heading_path=[], text=text)
    return Hit(chunk=chunk, score=score, ranks={"bm25": 1})


def test_rerank_reorders_by_pair_score_and_records_hybrid_rank():
    hits = [
        _hit("a", "middleware runs before and after", 0.03),
        _hit("b", "background tasks run after the response", 0.02),
    ]
    out = Reranker(scorer=KeywordScorer()).rerank("background tasks response", hits)
    assert [h.chunk.id for h in out] == ["b", "a"]
    assert out[0].ranks == {"bm25": 1, "hybrid": 2}
    assert hits[0].chunk.id == "a"  # input list is not mutated


def test_rerank_truncates_and_handles_empty():
    hits = [_hit(str(i), f"text {i}", 0.0) for i in range(5)]
    assert len(Reranker(scorer=KeywordScorer()).rerank("text", hits, k=2)) == 2
    assert Reranker(scorer=KeywordScorer()).rerank("q", []) == []
