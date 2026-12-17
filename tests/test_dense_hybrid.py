"""Dense index and hybrid retrieval against a real Chroma store, with a toy embedder.

The embedder is a deterministic bag-of-words hash, so these tests exercise the real
index build, persistence, staleness guard, query path and fusion without downloading
a neural model.
"""

from __future__ import annotations

import hashlib
import re

import numpy as np
import pytest

from docs_rag.ingest.chunking import Chunk
from docs_rag.retrieval.dense import DenseIndex, StaleIndexError
from docs_rag.retrieval.hybrid import HybridRetriever
from docs_rag.retrieval.pipeline import LockedRetriever, Retriever

DIM = 256


class HashEmbedder:
    """Unit-normalised bag of hashed words. Similar word sets -> high cosine."""

    def __init__(self, model_name: str = "toy-hash-v1") -> None:
        self.model_name = model_name

    def _vec(self, text: str) -> np.ndarray:
        v = np.zeros(DIM, dtype=np.float32)
        for w in re.findall(r"[a-z]+", text.lower()):
            v[int(hashlib.md5(w.encode()).hexdigest(), 16) % DIM] += 1.0
        n = np.linalg.norm(v)
        return v / n if n else v

    def embed_passages(self, texts, batch_size: int = 64) -> np.ndarray:
        return np.stack([self._vec(t) for t in texts])

    def embed_query(self, query: str) -> list[float]:
        return self._vec(query).tolist()


def chunk(cid: str, text: str) -> Chunk:
    doc = cid.split("#")[0]
    return Chunk(
        id=cid,
        doc_path=doc,
        url=f"https://example.test/{doc}",
        title=doc,
        heading_path=[doc],
        text=text,
    )


CHUNKS = [
    chunk("cors.md#0", "Enable CORS middleware to allow cross origin browser requests"),
    chunk("bg.md#0", "Background tasks run after the response is returned to the client"),
    chunk("db.md#0", "Connect a SQL database session with a dependency and close it"),
    chunk("tests.md#0", "Write tests with the TestClient and pytest"),
]


@pytest.fixture
def index(tmp_path) -> DenseIndex:
    idx = DenseIndex(embedder=HashEmbedder(), path=tmp_path / "chroma", name="test-index")  # type: ignore[arg-type]
    idx.build(CHUNKS)
    return idx


def test_build_then_search_returns_best_match_with_cosine(index):
    assert index.count() == len(CHUNKS)
    (top_id, top_sim), *_ = index.search("allow cross origin requests from the browser", k=2)
    assert top_id == "cors.md#0"
    assert 0.0 < top_sim <= 1.0


def test_fresh_index_passes_check(index):
    index.check_fresh(CHUNKS)


def test_changed_chunks_make_the_index_stale(index):
    edited = [*CHUNKS[:-1], chunk("tests.md#0", "Write tests with unittest instead")]
    with pytest.raises(StaleIndexError, match="chunks changed"):
        index.check_fresh(edited)


def test_different_embedding_model_makes_the_index_stale(index, tmp_path):
    reopened = DenseIndex(
        embedder=HashEmbedder("toy-hash-v2"), path=tmp_path / "chroma", name="test-index"
    )  # type: ignore[arg-type]
    with pytest.raises(StaleIndexError, match="embed model"):
        reopened.check_fresh(CHUNKS)


def test_rebuild_replaces_rather_than_appends(index):
    index.build(CHUNKS[:2])
    assert index.count() == 2


def test_index_persists_across_clients(index, tmp_path):
    reopened = DenseIndex(embedder=HashEmbedder(), path=tmp_path / "chroma", name="test-index")  # type: ignore[arg-type]
    reopened.check_fresh(CHUNKS)
    assert reopened.search("background tasks after response", k=1)[0][0] == "bg.md#0"


def test_hybrid_fuses_both_retrievers_and_keeps_their_signals(index):
    hybrid = HybridRetriever(chunks=CHUNKS, dense=index)
    hits = hybrid.search("close the database session dependency", k=3)
    assert hits[0].chunk.id == "db.md#0"
    assert set(hits[0].ranks) == {"bm25", "dense"}
    assert hits[0].ranks["bm25"] == 1 and hits[0].ranks["dense"] == 1
    assert 0.0 < hits[0].signals["dense"] <= 1.0
    assert [h.score for h in hits] == sorted((h.score for h in hits), reverse=True)


def test_hybrid_exposes_single_retriever_rankings(index):
    hybrid = HybridRetriever(chunks=CHUNKS, dense=index)
    assert hybrid.search_bm25("pytest TestClient", 1) == ["tests.md#0"]
    assert hybrid.search_dense("pytest TestClient", 1) == ["tests.md#0"]


def test_dense_ids_missing_from_chunks_are_ignored(index):
    # The index knows four chunks; the retriever is told about only two.
    hybrid = HybridRetriever(chunks=CHUNKS[:2], dense=index)
    ids = {h.chunk.id for h in hybrid.search("database tests cors background", k=10)}
    assert ids <= {"cors.md#0", "bg.md#0"}


class ReverseReranker:
    """Stands in for the cross-encoder: reverses the candidate order."""

    def __init__(self) -> None:
        self.seen = 0

    def rerank(self, query, candidates, k):
        self.seen = len(candidates)
        return list(reversed(candidates))[:k]


def test_pipeline_reranks_only_when_asked_and_over_the_wider_pool(index):
    hybrid = HybridRetriever(chunks=CHUNKS, dense=index)
    rr = ReverseReranker()
    pipeline = Retriever(hybrid=hybrid, reranker=rr, rerank_candidates=4)  # type: ignore[arg-type]
    plain = pipeline.search("cors browser", k=2, rerank=False)
    assert rr.seen == 0 and plain[0].chunk.id == "cors.md#0"
    reranked = pipeline.search("cors browser", k=2, rerank=True)
    assert rr.seen == 4 and reranked[0].chunk.id != "cors.md#0"


def test_locked_retriever_delegates(index):
    hybrid = HybridRetriever(chunks=CHUNKS, dense=index)
    locked = LockedRetriever(Retriever(hybrid=hybrid, reranker=ReverseReranker()))  # type: ignore[arg-type]
    assert locked.search("cors", k=1)[0].chunk.id == "cors.md#0"
