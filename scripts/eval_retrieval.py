"""Score every retrieval mode on the labelled questions in evals/questions.jsonl.

Usage:
    python scripts/eval_retrieval.py                      # summary table
    python scripts/eval_retrieval.py --failures           # also list each mode's misses at k=5
    python scripts/eval_retrieval.py --dump results.json  # per-question scores for analysis

Each line of the questions file:
    {"question": "...", "relevant": ["tutorial/cors.md"], "type": "paraphrase", "author": "..."}
`relevant` holds doc paths relative to the docs root (as in data/raw/fastapi/).
A question with an empty `relevant` list is unanswerable from the docs. Such questions are
left out of Hit@k, Recall@k and MRR (those metrics need a right answer to find) and are
counted separately; they are scored by the no-answer cutoff instead.
"""

from __future__ import annotations

import argparse
import json
import time
from pathlib import Path

from docs_rag.config import PROJECT_ROOT
from docs_rag.eval.metrics import dedupe, hit_at_k, recall_at_k, reciprocal_rank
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
    parser.add_argument("--dump", type=Path, help="write per-question scores as JSON")
    args = parser.parse_args()

    questions = load_questions(args.questions)
    answerable = [q for q in questions if q["relevant"]]
    n = len(answerable)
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

    print(f"{len(questions)} questions: {n} answerable, {len(questions) - n} unanswerable")
    print("(unanswerable questions are excluded from the metrics below)\n")
    header = "".join(f"{'Hit@' + str(k):>8}" for k in KS)
    header += "".join(f"{'Rec@' + str(k):>8}" for k in (5, 10)) + f"{'MRR':>8}{'ms/q':>8}"
    print(f"{'mode':<15}{header}")
    misses: dict[str, list[str]] = {}
    per_question: list[dict] = [dict(q, scores={}) for q in answerable]
    for name, run in modes.items():
        run("warm-up")  # load models first so ms/q measures search, not model loading
        start = time.perf_counter()
        rows = []
        for q, record in zip(answerable, per_question):
            ranked = dedupe(run(q["question"]))
            relevant = set(q["relevant"])
            s = {f"hit@{k}": hit_at_k(ranked, relevant, k) for k in KS}
            s |= {f"recall@{k}": recall_at_k(ranked, relevant, k) for k in (5, 10)}
            s["rr"] = reciprocal_rank(ranked, relevant)
            s["top3"] = ranked[:3]
            record["scores"][name] = s
            rows.append(s)
            if not s["hit@5"]:
                misses.setdefault(name, []).append(f"{q['question']}  -> got {ranked[:3]}")
        ms = (time.perf_counter() - start) * 1000 / n

        def mean(key: str, rows: list[dict] = rows) -> float:
            return sum(r[key] for r in rows) / n

        row = "".join(f"{mean(f'hit@{k}'):>8.3f}" for k in KS)
        row += "".join(f"{mean(f'recall@{k}'):>8.3f}" for k in (5, 10))
        print(f"{name:<15}{row}{mean('rr'):>8.3f}{ms:>8.0f}")

    if args.failures:
        for name, items in misses.items():
            print(f"\nMissed at k=5 by {name}:")
            for line in items:
                print(f"  - {line}")
    if args.dump:
        args.dump.write_text(json.dumps(per_question, indent=1), encoding="utf-8")
        print(f"\nPer-question scores written to {args.dump}")


if __name__ == "__main__":
    main()
