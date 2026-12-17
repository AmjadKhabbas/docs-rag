"""Query the retrieval pipeline from the command line.

Usage:
    python scripts/search.py "how do I declare a path parameter with a type?"
    python scripts/search.py -k 5 "background tasks after returning a response"
    python scripts/search.py --rerank "CORS allow origins"   # add the cross-encoder
"""

from __future__ import annotations

import argparse

from docs_rag.retrieval.pipeline import Retriever


def main() -> None:
    parser = argparse.ArgumentParser()
    parser.add_argument("query")
    parser.add_argument("-k", type=int, default=5)
    parser.add_argument("--rerank", action="store_true", help="rerank with the cross-encoder")
    args = parser.parse_args()

    retriever = Retriever()
    for i, hit in enumerate(retriever.search(args.query, k=args.k, rerank=args.rerank), 1):
        ranks = ", ".join(f"{name} #{r}" for name, r in hit.ranks.items())
        crumb = " > ".join(hit.chunk.heading_path) or hit.chunk.title
        print(f"{i}. [{hit.score:.4f}] {crumb}  ({ranks})")
        print(f"   {hit.chunk.url}")
        body = hit.chunk.text.split("\n", 1)[-1].replace("\n", " ")
        print(f"   {body[:160]}...\n")


if __name__ == "__main__":
    main()
