"""Score every retrieval mode on the labelled questions in evals/questions.jsonl.

Usage:
    python scripts/eval_retrieval.py                      # table with 95% bootstrap CIs
    python scripts/eval_retrieval.py --failures           # also list each mode's misses at k=5
    python scripts/eval_retrieval.py --dump results.json  # per-question scores for analysis
    python scripts/eval_retrieval.py --write-baseline     # record evals/retrieval_baseline.json
    python scripts/eval_retrieval.py --gate               # exit 1 if the default mode regressed

Each line of the questions file:
    {"question": "...", "relevant": ["tutorial/cors.md"], "type": "paraphrase", "author": "..."}
`relevant` holds doc paths relative to the docs root (as in data/raw/fastapi/).
A question with an empty `relevant` list is unanswerable from the docs. Such questions are
left out of Hit@k, Recall@k and MRR (those metrics need a right answer to find); the
no-answer cutoff is tuned on them separately (scripts/tune_cutoff.py).
"""

from __future__ import annotations

import argparse
import json
import sys
import time
from collections import defaultdict
from collections.abc import Callable
from pathlib import Path

from docs_rag.config import QUESTIONS_PATH, RETRIEVAL_BASELINE_PATH
from docs_rag.eval.gate import GATE_TOLERANCE, check, summarise
from docs_rag.eval.metrics import dedupe, hit_at_k, recall_at_k, reciprocal_rank
from docs_rag.eval.stats import bootstrap_ci, paired_bootstrap
from docs_rag.retrieval.pipeline import Retriever

KS = (1, 3, 5, 10)
CANDIDATES = 50  # chunks fetched per mode before collapsing to doc pages
DEFAULT_MODE = "hybrid"  # what the app serves; the gate protects this one


def load_questions(path: Path) -> list[dict]:
    with path.open(encoding="utf-8") as f:
        return [json.loads(line) for line in f if line.strip()]


def score_question(ranked: list[str], relevant: set[str]) -> dict[str, float]:
    s = {f"hit@{k}": hit_at_k(ranked, relevant, k) for k in KS}
    s |= {f"recall@{k}": recall_at_k(ranked, relevant, k) for k in (5, 10)}
    s["mrr"] = reciprocal_rank(ranked, relevant)
    return s


def build_modes(retriever: Retriever) -> dict[str, Callable[[str], list[str]]]:
    hybrid = retriever.hybrid
    doc_of = {c.id: c.doc_path for c in hybrid.chunks}
    return {
        "bm25": lambda q: [doc_of[i] for i in hybrid.search_bm25(q, CANDIDATES)],
        "dense": lambda q: [doc_of[i] for i in hybrid.search_dense(q, CANDIDATES)],
        "hybrid": lambda q: [h.chunk.doc_path for h in retriever.search(q, CANDIDATES, False)],
        "hybrid+rerank": lambda q: [
            h.chunk.doc_path for h in retriever.search(q, retriever.rerank_candidates, True)
        ],
    }


def run(questions: list[dict], modes: dict[str, Callable[[str], list[str]]]) -> dict:
    """Return {mode: {"per_question": [scores...], "ms_per_query": float}}."""
    results = {}
    for name, search in modes.items():
        search("warm-up")  # load models first so ms/q measures search, not model loading
        start = time.perf_counter()
        per_q = []
        for q in questions:
            ranked = dedupe(search(q["question"]))
            per_q.append(score_question(ranked, set(q["relevant"])) | {"top3": ranked[:3]})
        ms = (time.perf_counter() - start) * 1000 / len(questions)
        results[name] = {"per_question": per_q, "ms_per_query": ms}
    return results


def column(rows: list[dict], key: str) -> list[float]:
    return [r[key] for r in rows]


def print_table(results: dict) -> None:
    metrics = [f"hit@{k}" for k in KS] + ["recall@5", "recall@10", "mrr"]
    print(f"{'mode':<15}" + "".join(f"{m:>9}" for m in metrics) + f"{'ms/q':>8}")
    for name, r in results.items():
        rows = r["per_question"]
        means = "".join(f"{sum(column(rows, m)) / len(rows):>9.3f}" for m in metrics)
        print(f"{name:<15}{means}{r['ms_per_query']:>8.0f}")

    print("\n95% bootstrap CIs (10k resamples):")
    for name, r in results.items():
        rows = r["per_question"]
        cis = "  ".join(f"{m} {bootstrap_ci(column(rows, m))}" for m in ("hit@1", "hit@5", "mrr"))
        print(f"  {name:<14} {cis}")

    print(f"\nPaired vs {DEFAULT_MODE} (difference = mode - {DEFAULT_MODE}; * = CI excludes 0):")
    base = results[DEFAULT_MODE]["per_question"]
    for name, r in results.items():
        if name == DEFAULT_MODE:
            continue
        parts = []
        for m in ("hit@1", "hit@5", "mrr"):
            d = paired_bootstrap(column(r["per_question"], m), column(base, m))
            star = "*" if d.significant else " "
            parts.append(f"{m} {d.diff.mean:+.3f} [{d.diff.low:+.3f},{d.diff.high:+.3f}]{star}")
        print(f"  {name:<14} " + "  ".join(parts))


def print_breakdown(questions: list[dict], results: dict, field: str) -> None:
    groups: dict[str, list[int]] = defaultdict(list)
    for i, q in enumerate(questions):
        groups[q.get(field, "?")].append(i)
    if len(groups) < 2:
        return
    print(f"\nBy {field} ({DEFAULT_MODE}):")
    rows = results[DEFAULT_MODE]["per_question"]
    for g, idx in sorted(groups.items()):
        sub = [rows[i] for i in idx]
        print(
            f"  {g:<14} n={len(idx):<3} hit@5 {bootstrap_ci(column(sub, 'hit@5'))}"
            f"  mrr {bootstrap_ci(column(sub, 'mrr'))}"
        )


def gate(results: dict, baseline_path: Path) -> bool:
    baseline = json.loads(baseline_path.read_text(encoding="utf-8"))
    rows = check(summarise(results[DEFAULT_MODE]["per_question"]), baseline["metrics"])
    print(f"\nGate ({DEFAULT_MODE}, tolerance {GATE_TOLERANCE}):")
    for r in rows:
        status = "ok" if r.passed else "REGRESSED"
        print(f"  {r.metric:<9} {r.current:.3f}  baseline {r.baseline:.3f}  {status}")
    if baseline.get("n_questions") != len(results[DEFAULT_MODE]["per_question"]):
        print("  note: question count changed since the baseline; re-record it if intended")
    return all(r.passed for r in rows)


def main() -> None:
    parser = argparse.ArgumentParser()
    parser.add_argument("--questions", type=Path, default=QUESTIONS_PATH)
    parser.add_argument("--modes", nargs="+", help="subset of modes to run")
    parser.add_argument("--failures", action="store_true", help="list misses at k=5 per mode")
    parser.add_argument("--dump", type=Path, help="write per-question scores as JSON")
    parser.add_argument("--write-baseline", action="store_true")
    parser.add_argument("--gate", action="store_true", help="exit 1 on regression vs baseline")
    parser.add_argument("--baseline", type=Path, default=RETRIEVAL_BASELINE_PATH)
    args = parser.parse_args()

    questions = load_questions(args.questions)
    answerable = [q for q in questions if q["relevant"]]
    print(
        f"{len(questions)} questions: {len(answerable)} answerable, "
        f"{len(questions) - len(answerable)} unanswerable (excluded here)\n"
    )
    modes = build_modes(Retriever())
    if args.gate or args.write_baseline:
        modes = {DEFAULT_MODE: modes[DEFAULT_MODE]} if not args.modes else modes
    if args.modes:
        modes = {m: modes[m] for m in args.modes}
    results = run(answerable, modes)

    if DEFAULT_MODE in results and len(results) > 1:
        print_table(results)
        print_breakdown(answerable, results, "type")
        print_breakdown(answerable, results, "author")
    else:
        for name, r in results.items():
            s = summarise(r["per_question"])
            print(f"{name}: " + "  ".join(f"{m} {v:.3f}" for m, v in s.items()))

    if args.failures:
        for name, r in results.items():
            misses = [
                f"{q['question']}  -> got {s['top3']}"
                for q, s in zip(answerable, r["per_question"], strict=True)
                if not s["hit@5"]
            ]
            print(f"\nMissed at k=5 by {name}:" + "".join(f"\n  - {m}" for m in misses))
    if args.dump:
        dump = [
            q | {"scores": {name: r["per_question"][i] for name, r in results.items()}}
            for i, q in enumerate(answerable)
        ]
        args.dump.write_text(json.dumps(dump, indent=1), encoding="utf-8")
        print(f"\nPer-question scores written to {args.dump}")
    if args.write_baseline:
        record = {
            "mode": DEFAULT_MODE,
            "n_questions": len(answerable),
            "metrics": summarise(results[DEFAULT_MODE]["per_question"]),
            "recorded": time.strftime("%Y-%m-%d"),
        }
        args.baseline.write_text(json.dumps(record, indent=2) + "\n", encoding="utf-8")
        print(f"\nBaseline written to {args.baseline}")
    if args.gate and not gate(results, args.baseline):
        sys.exit(1)


if __name__ == "__main__":
    main()
