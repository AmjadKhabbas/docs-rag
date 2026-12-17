"""Per-client token-bucket rate limiting for the endpoint that costs money (/ask).

Each client gets a bucket of `burst` tokens that refills at `rate_per_min / 60` tokens
per second. A request spends one token; an empty bucket means 429 with a Retry-After
telling the client exactly when the next token arrives.

In-process on purpose: one replica, no shared store. Behind several replicas the limit
becomes per-replica (N replicas allow N times the rate), which is acceptable as a spend
guard. A strict global limit would need Redis or the ingress's own limiter.

Buckets idle long enough to have refilled completely carry no information, so they are
pruned; memory stays bounded by the number of recently active clients.
"""

from __future__ import annotations

import math
import threading
import time
from collections.abc import Callable
from dataclasses import dataclass


@dataclass
class _Bucket:
    tokens: float
    updated: float


class TokenBucketLimiter:
    def __init__(
        self,
        rate_per_min: float,
        burst: int,
        clock: Callable[[], float] = time.monotonic,
        max_clients: int = 10_000,
    ) -> None:
        if rate_per_min <= 0 or burst < 1:
            raise ValueError("rate_per_min must be > 0 and burst >= 1")
        self.rate = rate_per_min / 60.0  # tokens per second
        self.burst = float(burst)
        self.clock = clock
        self.max_clients = max_clients
        self._buckets: dict[str, _Bucket] = {}
        self._lock = threading.Lock()

    def acquire(self, client: str) -> float:
        """Spend a token for `client`. Returns 0.0 if allowed, else seconds until allowed."""
        now = self.clock()
        with self._lock:
            b = self._buckets.get(client)
            if b is None:
                if len(self._buckets) >= self.max_clients:
                    self._prune(now)
                b = self._buckets[client] = _Bucket(self.burst, now)
            else:
                b.tokens = min(self.burst, b.tokens + (now - b.updated) * self.rate)
                b.updated = now
            if b.tokens >= 1.0:
                b.tokens -= 1.0
                return 0.0
            return (1.0 - b.tokens) / self.rate

    def _prune(self, now: float) -> None:
        full_after = self.burst / self.rate  # seconds for an empty bucket to refill
        stale = [k for k, b in self._buckets.items() if now - b.updated >= full_after]
        for k in stale:
            del self._buckets[k]
        if len(self._buckets) >= self.max_clients:  # all active: drop the oldest
            oldest = min(self._buckets, key=lambda k: self._buckets[k].updated)
            del self._buckets[oldest]

    def __len__(self) -> int:
        return len(self._buckets)


def retry_after_header(wait_s: float) -> str:
    return str(max(1, math.ceil(wait_s)))
