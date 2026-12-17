"""Load-test a running docs-rag server and report latency percentiles and throughput.

    uvicorn docs_rag.api.app:app --port 8000          # in another terminal
    python scripts/bench_latency.py                    # /search, 1 and 4 concurrent clients
    python scripts/bench_latency.py --concurrency 1 8 --requests 400 --out bench.json

Queries are the eval questions, cycled, so the load looks like real traffic rather than
one cached string. /search is benchmarked by default because it is the part this
project owns (BM25 + embeddings + fusion); /ask latency is dominated by the LLM and is
reported per request in the API response (`retrieval_ms`, `generation_ms`).

Percentiles are nearest-rank over all requests after a warm-up. Throughput is completed
requests divided by wall time. Retrieval is serialised by a lock (the local models are
shared state), so extra concurrency raises throughput only as far as HTTP overhead and
the threadpool allow; the table shows where latency starts to queue.
"""

from __future__ import annotations

import argparse
import json
import math
import platform
import statistics
import sys
import time
from concurrent.futures import ThreadPoolExecutor
from itertools import cycle, islice
from pathlib import Path

import httpx

from docs_rag.config import QUESTIONS_PATH


def percentile(sorted_values: list[float], p: float) -> float:
    """Nearest-rank percentile (p in 0..100) of an already sorted list."""
    if not sorted_values:
        raise ValueError("no values")
    rank = max(1, math.ceil(p / 100 * len(sorted_values)))
    return sorted_values[rank - 1]


def load_queries() -> list[str]:
    with QUESTIONS_PATH.open(encoding="utf-8") as f:
        return [json.loads(line)["question"] for line in f if line.strip()]


def run(base_url: str, queries: list[str], n: int, concurrency: int, k: int) -> dict:
    latencies: list[float] = []
    errors = 0
    with httpx.Client(base_url=base_url, timeout=60) as client:

        def one(q: str) -> float | None:
            t0 = time.perf_counter()
            r = client.post("/search", json={"query": q, "k": k})
            return (time.perf_counter() - t0) * 1000 if r.status_code == 200 else None

        for q in queries[: min(10, len(queries))]:  # warm-up: models, caches, connections
            one(q)
        t0 = time.perf_counter()
        with ThreadPoolExecutor(max_workers=concurrency) as pool:
            for ms in pool.map(one, islice(cycle(queries), n)):
                if ms is None:
                    errors += 1
                else:
                    latencies.append(ms)
        wall = time.perf_counter() - t0

    latencies.sort()
    return {
        "concurrency": concurrency,
        "requests": n,
        "errors": errors,
        "p50_ms": round(percentile(latencies, 50), 1),
        "p95_ms": round(percentile(latencies, 95), 1),
        "p99_ms": round(percentile(latencies, 99), 1),
        "mean_ms": round(statistics.fmean(latencies), 1),
        "throughput_rps": round(len(latencies) / wall, 1),
    }


def main() -> int:
    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawTextHelpFormatter)
    ap.add_argument("--url", default="http://127.0.0.1:8000")
    ap.add_argument("--requests", type=int, default=200)
    ap.add_argument("--concurrency", type=int, nargs="+", default=[1, 4])
    ap.add_argument("--k", type=int, default=5)
    ap.add_argument("--out", type=Path, help="write results as JSON")
    args = ap.parse_args()

    queries = load_queries()
    results = [run(args.url, queries, args.requests, c, args.k) for c in args.concurrency]

    print(f"POST /search, k={args.k}, {args.requests} requests per row\n")
    print(f"{'clients':>7} {'p50 ms':>8} {'p95 ms':>8} {'p99 ms':>8} {'req/s':>7} {'errors':>6}")
    for r in results:
        print(
            f"{r['concurrency']:>7} {r['p50_ms']:>8} {r['p95_ms']:>8} {r['p99_ms']:>8} "
            f"{r['throughput_rps']:>7} {r['errors']:>6}"
        )
    if args.out:
        meta = {
            "endpoint": "/search",
            "k": args.k,
            "python": platform.python_version(),
            "machine": platform.processor() or platform.machine(),
            "recorded": time.strftime("%Y-%m-%d"),
        }
        args.out.write_text(json.dumps({"meta": meta, "results": results}, indent=2) + "\n")
    return 1 if any(r["errors"] for r in results) else 0


if __name__ == "__main__":
    sys.exit(main())
