"""End-to-end answer evaluation: run the answerer on every question, then grade it.

This spends API credits (one answer call per question that passes the retrieval gate,
plus one judge call per answered question), so it prints the plan and asks first.

Usage:
    python scripts/eval_answers.py                 # all questions, asks before spending
    python scripts/eval_answers.py --limit 10 -y   # quick smoke run, no prompt
    python scripts/eval_answers.py --no-judge      # deterministic metrics only (cheaper)

Writes per-question records to evals/runs/answers-<timestamp>.jsonl and prints a summary
with 95% bootstrap CIs.
"""

from __future__ import annotations

import argparse
import json
import time
from concurrent.futures import ThreadPoolExecutor
from dataclasses import asdict

from docs_rag.config import ANSWER_MODEL, ANSWER_RUNS_DIR, JUDGE_MODEL, QUESTIONS_PATH
from docs_rag.eval.judge import ClaudeJudge, deterministic_scores
from docs_rag.eval.stats import bootstrap_ci
from docs_rag.generation.answer import Answerer, ClaudeLLM
from docs_rag.retrieval.pipeline import LockedRetriever, Retriever


def summarise(records: list[dict]) -> None:
    def metric(name: str, rows: list[dict]) -> None:
        vals = [r["scores"][name] for r in rows if r["scores"].get(name) is not None]
        if vals:
            print(f"  {name:<22} n={len(vals):<3} {bootstrap_ci(vals)}")

    answerable = [r for r in records if r["relevant"]]
    unanswerable = [r for r in records if not r["relevant"]]
    print("\nAll questions:")
    metric("abstention_correct", records)
    print(f"Answerable ({len(answerable)}):")
    for m in (
        "abstention_correct",
        "citation_hit",
        "citation_precision",
        "faithful",
        "answers_question",
    ):
        metric(m, answerable)
    print(f"Unanswerable ({len(unanswerable)}):")
    metric("abstention_correct", unanswerable)
    gated = sum(r["answer"]["abstain_reason"] == "low_similarity" for r in unanswerable)
    print(
        f"  declined by retrieval cutoff: {gated}, by the model: "
        f"{sum(r['answer']['abstain_reason'] == 'model' for r in unanswerable)}"
    )

    invalid = sum(r["scores"]["invalid_citations"] for r in records)
    tokens_in = sum(r["answer"]["usage"]["input_tokens"] for r in records)
    tokens_out = sum(r["answer"]["usage"]["output_tokens"] for r in records)
    gen = sorted(r["answer"]["generation_ms"] for r in records if r["answer"]["generation_ms"])
    print(f"\nInvalid citation ids dropped: {int(invalid)}")
    print(f"Answer tokens: {tokens_in} in / {tokens_out} out")
    if gen:
        print(
            f"Generation latency: p50 {gen[len(gen) // 2]:.0f} ms, "
            f"p90 {gen[int(len(gen) * 0.9)]:.0f} ms"
        )


def main() -> None:
    parser = argparse.ArgumentParser()
    parser.add_argument("--limit", type=int)
    parser.add_argument("--no-judge", action="store_true")
    parser.add_argument("--workers", type=int, default=4)
    parser.add_argument("-y", "--yes", action="store_true", help="don't ask before spending")
    args = parser.parse_args()

    with QUESTIONS_PATH.open(encoding="utf-8") as f:
        questions = [json.loads(line) for line in f if line.strip()]
    questions = questions[: args.limit] if args.limit else questions

    print(
        f"{len(questions)} questions. Answer model {ANSWER_MODEL}"
        + ("" if args.no_judge else f", judge model {JUDGE_MODEL}")
        + "."
    )
    print(
        f"Up to {len(questions)} answer calls"
        + ("" if args.no_judge else f" and up to {len(questions)} judge calls")
        + "."
    )
    if not args.yes and input("Proceed? [y/N] ").strip().lower() != "y":
        return

    answerer = Answerer(LockedRetriever(Retriever()), ClaudeLLM())
    judge = None if args.no_judge else ClaudeJudge()

    def evaluate(q: dict) -> dict:
        answer = answerer.ask(q["question"])
        scores = deterministic_scores(answer, q["relevant"])
        verdict = None
        if judge and answer.answerable:
            v = judge.grade(q["question"], answer.sources_text, answer.text)
            verdict = v.model_dump()
            scores |= {"faithful": float(v.faithful), "answers_question": float(v.answers_question)}
        record = asdict(answer)
        record.pop("sources_text")  # large; reconstructible from the index
        return q | {"answer": record, "scores": scores, "verdict": verdict}

    with ThreadPoolExecutor(max_workers=args.workers) as pool:
        records = list(pool.map(evaluate, questions))

    ANSWER_RUNS_DIR.mkdir(parents=True, exist_ok=True)
    out = ANSWER_RUNS_DIR / f"answers-{time.strftime('%Y%m%d-%H%M%S')}.jsonl"
    with out.open("w", encoding="utf-8") as f:
        for r in records:
            f.write(json.dumps(r, ensure_ascii=False) + "\n")
    summarise(records)
    print(f"\nPer-question records: {out}")


if __name__ == "__main__":
    main()
