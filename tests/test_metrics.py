from docs_rag.eval.metrics import dedupe, recall_at_k, reciprocal_rank


def test_dedupe_keeps_first_position():
    assert dedupe(["a.md", "b.md", "a.md", "c.md"]) == ["a.md", "b.md", "c.md"]


def test_recall_at_k():
    ranked = ["a.md", "b.md", "c.md"]
    assert recall_at_k(ranked, {"b.md"}, k=2) == 1.0
    assert recall_at_k(ranked, {"c.md"}, k=2) == 0.0
    assert recall_at_k(ranked, {"x.md", "c.md"}, k=3) == 1.0  # any relevant doc counts


def test_reciprocal_rank():
    ranked = ["a.md", "b.md", "c.md"]
    assert reciprocal_rank(ranked, {"a.md"}) == 1.0
    assert reciprocal_rank(ranked, {"c.md", "b.md"}) == 0.5  # first relevant one wins
    assert reciprocal_rank(ranked, {"x.md"}) == 0.0
    assert reciprocal_rank([], {"a.md"}) == 0.0
