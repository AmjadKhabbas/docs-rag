"""Compare embedding models inside the full hybrid pipeline, with paired bootstrap tests.

Each model gets its own Chroma index under data/experiments/<model>/, so the main
index is untouched. The first model listed is the baseline the others are compared to.

Usage:
    python scripts/compare_embedders.py BAAI/bge-small-en-v1.5 BAAI/bge-base-en-v1.5
"""

from __future__ import annotations

import argparse
import json
import time

from docs_rag.config import CHUNKS_PATH, DATA_DIR, QUESTIONS_PATH
from docs_rag.eval.metrics import dedupe, hit_at_k, reciprocal_rank
from docs_rag.eval.stats import bootstrap_ci, paired_bootstrap
from docs_rag.ingest.chunking import read_jsonl
from docs_rag.retrieval.dense import DenseIndex, Embedder
from docs_rag.retrieval.hybrid import HybridRetriever

# BGE v1.5 models share this query instruction.
BGE_PREFIX = "Represent this sentence for searching relevant passages: "


def main() -> None:
    parser = argparse.ArgumentParser()
    parser.add_argument("models", nargs="+")
    parser.add_argument("--rebuild", action="store_true")
    args = parser.parse_args()

    chunks = read_jsonl(CHUNKS_PATH)
    with QUESTIONS_PATH.open(encoding="utf-8") as f:
        questions = [q for q in map(json.loads, f) if q["relevant"]]

    scores: dict[str, dict[str, list[float]]] = {}
    for model in args.models:
        path = DATA_DIR / "experiments" / model.replace("/", "__")
        index = DenseIndex(Embedder(model, BGE_PREFIX if "bge" in model.lower() else ""), path)
        if args.rebuild or index.count() == 0:
            t0 = time.perf_counter()
            index.build(chunks)
            print(f"{model}: indexed in {time.perf_counter() - t0:.0f}s")
        index.check_fresh(chunks)
        hybrid = HybridRetriever(chunks, dense=index)
        hybrid.search("warm-up", k=1)
        t0 = time.perf_counter()
        per_q: dict[str, list[float]] = {"hit@1": [], "hit@5": [], "mrr": []}
        for q in questions:
            ranked = dedupe([h.chunk.doc_path for h in hybrid.search(q["question"], k=50)])
            rel = set(q["relevant"])
            per_q["hit@1"].append(hit_at_k(ranked, rel, 1))
            per_q["hit@5"].append(hit_at_k(ranked, rel, 5))
            per_q["mrr"].append(reciprocal_rank(ranked, rel))
        ms = (time.perf_counter() - t0) * 1000 / len(questions)
        scores[model] = per_q
        cis = "  ".join(f"{m} {bootstrap_ci(v)}" for m, v in per_q.items())
        print(f"{model:<32} {cis}  {ms:.0f} ms/q")

    base = args.models[0]
    for model in args.models[1:]:
        parts = []
        for m in ("hit@1", "hit@5", "mrr"):
            d = paired_bootstrap(scores[model][m], scores[base][m])
            flag = "*" if d.significant else ""
            parts.append(
                f"{m} {d.diff.mean:+.3f} [{d.diff.low:+.3f},{d.diff.high:+.3f}]{flag} "
                f"(+{d.wins}/-{d.losses})"
            )
        print(f"\n{model} vs {base}: " + "  ".join(parts))


if __name__ == "__main__":
    main()
