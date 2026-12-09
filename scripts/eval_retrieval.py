"""Score every retrieval mode on the labelled questions in evals/questions.jsonl.

Usage:
    python scripts/eval_retrieval.py              # summary table
    python scripts/eval_retrieval.py --failures   # also list the questions each mode missed

Each line of the questions file: {"question": "...", "relevant": ["tutorial/cors.md", ...]}
`relevant` holds doc paths relative to the docs root (as in data/raw/fastapi/).
"""

from __future__ import annotations

import argparse
import json
import time
from pathlib import Path

from docs_rag.config import PROJECT_ROOT
from docs_rag.eval.metrics import dedupe, recall_at_k, reciprocal_rank
from docs_rag.retrieval.pipeline import Retriever

QUESTIONS_PATH = PROJECT_ROOT / "evals" / "questions.jsonl"
KS = (1, 3, 5, 10)
CANDIDATES = 50  # chunks fetched per mode before collapsing to doc pages


def load_questions(path: Path) -> list[dict]:
    with path.open(encoding="utf-8") as f:
        return [json.loads(line) for line in f if line.strip()]


def main() -> None:
    parser = argparse.ArgumentParser()
    parser.add_argument("--questions", type=Path, default=QUESTIONS_PATH)
    parser.add_argument("--failures", action="store_true", help="list misses at k=5 per mode")
    args = parser.parse_args()

    questions = load_questions(args.questions)
    retriever = Retriever()
    hybrid = retriever.hybrid
    doc_of = {c.id: c.doc_path for c in hybrid.chunks}

    modes = {
        "bm25": lambda q: [doc_of[i] for i in hybrid.search_bm25(q, CANDIDATES)],
        "dense": lambda q: [doc_of[i] for i in hybrid.search_dense(q, CANDIDATES)],
        "hybrid": lambda q: [h.chunk.doc_path for h in retriever.search(q, CANDIDATES, False)],
        "hybrid+rerank": lambda q: [
            h.chunk.doc_path for h in retriever.search(q, retriever.rerank_candidates, True)
        ],
    }

    header = "".join(f"{'R@' + str(k):>8}" for k in KS) + f"{'MRR':>8}{'ms/q':>8}"
    print(f"{len(questions)} questions\n\n{'mode':<15}{header}")
    misses: dict[str, list[str]] = {}
    for name, run in modes.items():
        recalls = {k: 0.0 for k in KS}
        mrr = 0.0
        run("warm-up")  # load models first so ms/q measures search, not model loading
        start = time.perf_counter()
        for q in questions:
            ranked = dedupe(run(q["question"]))
            relevant = set(q["relevant"])
            for k in KS:
                recalls[k] += recall_at_k(ranked, relevant, k)
            mrr += reciprocal_rank(ranked, relevant)
            if not recall_at_k(ranked, relevant, 5):
                misses.setdefault(name, []).append(f"{q['question']}  -> got {ranked[:3]}")
        ms = (time.perf_counter() - start) * 1000 / len(questions)
        n = len(questions)
        row = "".join(f"{recalls[k] / n:>8.3f}" for k in KS) + f"{mrr / n:>8.3f}{ms:>8.0f}"
        print(f"{name:<15}{row}")

    if args.failures:
        for name, items in misses.items():
            print(f"\nMissed at k=5 by {name}:")
            for line in items:
                print(f"  - {line}")


if __name__ == "__main__":
    main()
