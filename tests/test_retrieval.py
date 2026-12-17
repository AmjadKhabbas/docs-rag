from docs_rag.retrieval.bm25 import BM25, tokenize
from docs_rag.retrieval.hybrid import reciprocal_rank_fusion


def test_tokenize_keeps_identifiers_and_their_parts():
    tokens = tokenize("Use response_model with HTTPException in the app")
    assert "response_model" in tokens
    assert {"response", "model"} <= set(tokens)
    assert "httpexception" in tokens
    assert "the" not in tokens


def test_bm25_ranks_relevant_doc_first():
    docs = [
        "Path parameters are declared in the path string with Python format syntax.",
        "Background tasks run after returning a response.",
        "Query parameters are function parameters that are not path parameters.",
    ]
    index = BM25(docs)
    top = index.search("background task after response", k=3)
    assert top[0][0] == 1
    # Docs sharing no query term get no score and are dropped.
    assert all(score > 0 for _, score in top)


def test_bm25_rarer_terms_weigh_more():
    docs = ["fastapi fastapi depends", "fastapi app", "fastapi router", "fastapi"]
    index = BM25(docs)
    assert index.idf["depends"] > index.idf["fastapi"]


def test_bm25_handles_empty_query_and_corpus():
    assert BM25(["some text"]).search("", k=5) == []
    assert BM25([]).search("anything", k=5) == []


def test_rrf_rewards_agreement_between_retrievers():
    fused = reciprocal_rank_fusion([["a", "b", "c"], ["b", "a", "d"]], k=60)
    ids = [doc_id for doc_id, _ in fused]
    assert set(ids[:2]) == {"a", "b"}
    assert ids.index("c") > ids.index("b")
    assert len(ids) == 4


def test_rrf_score_formula():
    fused = dict(reciprocal_rank_fusion([["x"], ["y", "x"]], k=60))
    assert abs(fused["x"] - (1 / 61 + 1 / 62)) < 1e-12


def test_rrf_ties_break_deterministically():
    fused = reciprocal_rank_fusion([["b"], ["a"]], k=60)
    assert [i for i, _ in fused] == ["a", "b"]


def test_corpus_fingerprint_tracks_text_changes():
    from docs_rag.ingest.chunking import Chunk
    from docs_rag.retrieval.dense import corpus_fingerprint

    def chunk(text: str) -> Chunk:
        return Chunk(id="a#0", doc_path="a.md", url="u", title="t", heading_path=[], text=text)

    assert corpus_fingerprint([chunk("x")]) == corpus_fingerprint([chunk("x")])
    assert corpus_fingerprint([chunk("x")]) != corpus_fingerprint([chunk("y")])
