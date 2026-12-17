"""Compare cross-encoder rerankers over the same hybrid candidates, with paired tests.

Hybrid candidates (top 30) are computed once per question, so every reranker sees
identical input and only the reordering differs.

Usage:
    python scripts/compare_rerankers.py
    python scripts/compare_rerankers.py BAAI/bge-reranker-base cross-encoder/ms-marco-MiniLM-L-6-v2
"""

from __future__ import annotations

import argparse
import json
import time
from collections.abc import Callable

from docs_rag.config import QUESTIONS_PATH, RERANK_CANDIDATES
from docs_rag.eval.metrics import dedupe, hit_at_k, reciprocal_rank
from docs_rag.eval.stats import paired_bootstrap
from docs_rag.retrieval.hybrid import Hit, HybridRetriever
from docs_rag.retrieval.rerank import Reranker

DEFAULT_MODELS = [
    "cross-encoder/ms-marco-MiniLM-L-6-v2",
    "BAAI/bge-reranker-base",
    "BAAI/bge-reranker-v2-m3",
    "mixedbread-ai/mxbai-rerank-base-v1",
]
METRICS = ("hit@1", "hit@5", "mrr")


def main() -> None:
    parser = argparse.ArgumentParser()
    parser.add_argument("models", nargs="*", default=DEFAULT_MODELS)
    args = parser.parse_args()

    with QUESTIONS_PATH.open(encoding="utf-8") as f:
        questions = [q for q in map(json.loads, f) if q["relevant"]]
    hybrid = HybridRetriever()
    candidates = {
        q["question"]: hybrid.search(q["question"], k=RERANK_CANDIDATES) for q in questions
    }

    def score(order: Callable[[str], list[Hit]]) -> tuple[dict[str, list[float]], float]:
        out: dict[str, list[float]] = {m: [] for m in METRICS}
        t0 = time.perf_counter()
        for q in questions:
            ranked = dedupe([h.chunk.doc_path for h in order(q["question"])])
            rel = set(q["relevant"])
            out["hit@1"].append(hit_at_k(ranked, rel, 1))
            out["hit@5"].append(hit_at_k(ranked, rel, 5))
            out["mrr"].append(reciprocal_rank(ranked, rel))
        return out, (time.perf_counter() - t0) * 1000 / len(questions)

    base, _ = score(lambda q: candidates[q])
    print(
        "hybrid (no rerank)  "
        + "  ".join(f"{m} {sum(base[m]) / len(base[m]):.3f}" for m in METRICS)
    )
    print("Reranked: value (change vs hybrid [95% paired CI], * = significant)")
    for name in args.models:
        reranker = Reranker(name)
        reranker.rerank("warm-up", candidates[questions[0]["question"]][:2])
        s, ms = score(lambda q, r=reranker: r.rerank(q, candidates[q]))
        parts = []
        for m in METRICS:
            d = paired_bootstrap(s[m], base[m])
            flag = "*" if d.significant else ""
            parts.append(
                f"{m} {sum(s[m]) / len(s[m]):.3f} "
                f"({d.diff.mean:+.3f} [{d.diff.low:+.3f},{d.diff.high:+.3f}]{flag})"
            )
        print(f"  {name:<38} " + "  ".join(parts) + f"  +{ms:.0f} ms/q")


if __name__ == "__main__":
    main()
