"""Query the hybrid retriever from the command line.

Usage:
    python scripts/search.py "how do I declare a path parameter with a type?"
    python scripts/search.py -k 5 "background tasks after returning a response"
"""

from __future__ import annotations

import argparse

from docs_rag.retrieval.hybrid import HybridRetriever


def main() -> None:
    parser = argparse.ArgumentParser()
    parser.add_argument("query")
    parser.add_argument("-k", type=int, default=5)
    args = parser.parse_args()

    retriever = HybridRetriever()
    for i, hit in enumerate(retriever.search(args.query, k=args.k), start=1):
        ranks = ", ".join(f"{name} #{r}" for name, r in hit.ranks.items())
        crumb = " > ".join(hit.chunk.heading_path) or hit.chunk.title
        print(f"{i}. [{hit.score:.4f}] {crumb}  ({ranks})")
        print(f"   {hit.chunk.url}")
        body = hit.chunk.text.split("\n", 1)[-1].replace("\n", " ")
        print(f"   {body[:160]}...\n")


if __name__ == "__main__":
    main()
