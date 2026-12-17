"""Ask a question and get a cited answer from the FastAPI docs.

Usage:
    python scripts/ask.py "How do I run code after returning a response?"
"""

from __future__ import annotations

import argparse

from docs_rag.generation.answer import Answerer, ClaudeLLM
from docs_rag.retrieval.pipeline import Retriever


def main() -> None:
    parser = argparse.ArgumentParser()
    parser.add_argument("question")
    args = parser.parse_args()

    answer = Answerer(Retriever(), ClaudeLLM()).ask(args.question)
    print(answer.text)
    if answer.citations:
        print("\nSources:")
        for s in answer.citations:
            print(f"  [{s.id}] {s.url}  ({s.section})")
    sim = f"{answer.top_similarity:.3f}" if answer.top_similarity is not None else "n/a"
    print(
        f"\n(top similarity {sim}, retrieval {answer.retrieval_ms:.0f} ms, "
        f"generation {answer.generation_ms:.0f} ms, "
        f"{answer.usage.input_tokens} in / {answer.usage.output_tokens} out tokens)"
    )


if __name__ == "__main__":
    main()
