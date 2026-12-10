"""Retrieval metrics. Relevance is judged per doc page, not per chunk.

`ranked_docs` is the list of doc paths a retriever returned, best first. Several
chunks can come from the same page, so call `dedupe` first: it keeps each page's
first (best) position.

All three metrics are only defined for answerable questions (non-empty `relevant`);
the harness scores unanswerable questions separately.
"""

from __future__ import annotations

from collections.abc import Collection, Sequence


def dedupe(doc_paths: Sequence[str]) -> list[str]:
    """Drop repeated doc paths, keeping the first occurrence."""
    return list(dict.fromkeys(doc_paths))


def hit_at_k(ranked_docs: Sequence[str], relevant: Collection[str], k: int) -> float:
    """1.0 if any relevant doc is in the top k, else 0.0."""
    return 1.0 if any(d in relevant for d in ranked_docs[:k]) else 0.0


def recall_at_k(ranked_docs: Sequence[str], relevant: Collection[str], k: int) -> float:
    """Fraction of the relevant docs that appear in the top k."""
    if not relevant:
        raise ValueError("recall is undefined for a question with no relevant docs")
    top = set(ranked_docs[:k])
    return sum(d in top for d in relevant) / len(relevant)


def reciprocal_rank(ranked_docs: Sequence[str], relevant: Collection[str]) -> float:
    """1 / position of the first relevant doc (1st -> 1.0, 2nd -> 0.5); 0.0 if none."""
    for position, doc in enumerate(ranked_docs, start=1):
        if doc in relevant:
            return 1.0 / position
    return 0.0
