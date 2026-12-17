"""Tune the retrieval-side abstention cutoff on labelled answerable/unanswerable questions.

The signal is the best dense cosine similarity among the chunks the answerer would see
(the same `top_dense_similarity` the Answerer uses). Questions are split into a tuning
half and a held-out half, stratified by answerability, with a fixed seed. The cutoff is
chosen on the tuning half only; the held-out half reports how well it generalises.

Selection rule: the highest cutoff that still keeps at least `--min-keep` of answerable
questions (a wrong abstention on an answerable question is worse than spending one LLM
call on an unanswerable one, which the model can still decline). Among those, maximise
the share of unanswerable questions caught.

Usage:
    python scripts/tune_cutoff.py                # prints results, writes evals/cutoff.json
    python scripts/tune_cutoff.py --min-keep 0.98
"""

from __future__ import annotations

import argparse
import json

from docs_rag.config import ANSWER_K, CUTOFF_PATH, QUESTIONS_PATH
from docs_rag.eval.cutoff import choose_cutoff, rates, stratified_split
from docs_rag.generation.answer import top_dense_similarity
from docs_rag.retrieval.pipeline import Retriever


def main() -> None:
    parser = argparse.ArgumentParser()
    parser.add_argument("--min-keep", type=float, default=0.95)
    parser.add_argument("--seed", type=int, default=13)
    args = parser.parse_args()

    with QUESTIONS_PATH.open(encoding="utf-8") as f:
        questions = [json.loads(line) for line in f if line.strip()]
    retriever = Retriever()

    def score(q: dict) -> tuple[float, bool]:
        sim = top_dense_similarity(retriever.search(q["question"], k=ANSWER_K, rerank=False))
        return (sim if sim is not None else 0.0), bool(q["relevant"])

    tune_q, test_q = stratified_split(questions, args.seed)
    tune, test = [score(q) for q in tune_q], [score(q) for q in test_q]
    cutoff = choose_cutoff(tune, args.min_keep)

    print(f"{len(tune)} tuning / {len(test)} held-out questions")
    for name, rows in (("tune", tune), ("held-out", test)):
        kept, caught = rates(rows, cutoff)
        ans = sorted(s for s, a in rows if a)
        una = sorted(s for s, a in rows if not a)
        print(
            f"  {name:<9} answerable kept {kept:.0%} | unanswerable caught {caught:.0%} | "
            f"sim answerable min {ans[0]:.3f} | unanswerable max {una[-1]:.3f}"
        )
    print(f"cutoff = {cutoff:.3f}  (min-keep {args.min_keep:.0%} on the tuning half)")
    print("Unanswerable questions that pass the cutoff (the model must decline these):")
    for q, (s, _) in zip(tune_q + test_q, tune + test, strict=True):
        if not q["relevant"] and s >= cutoff:
            print(f"  {s:.3f}  {q['question']}")

    kept, caught = rates(test, cutoff)
    CUTOFF_PATH.write_text(
        json.dumps(
            {
                "min_dense_similarity": round(cutoff, 4),
                "min_keep": args.min_keep,
                "seed": args.seed,
                "held_out": {
                    "answerable_kept": kept,
                    "unanswerable_caught": caught,
                    "n": len(test),
                },
            },
            indent=2,
        )
        + "\n",
        encoding="utf-8",
    )
    print(f"written to {CUTOFF_PATH}")


if __name__ == "__main__":
    main()
