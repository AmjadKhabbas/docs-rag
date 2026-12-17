"""A small thread-safe LRU + TTL cache for answers to repeated questions.

Keyed on a normalised question (case, surrounding whitespace and repeated spaces
folded), so "How do I add CORS?" and "how do i add cors? " share an entry. Only
successful answers are cached by the caller: errors must not stick.

In-process on purpose: one container serves one cache. Several replicas would want a
shared store (e.g. Redis) keyed the same way.
"""

from __future__ import annotations

import threading
import time
from collections import OrderedDict
from collections.abc import Callable
from typing import Generic, TypeVar

V = TypeVar("V")


def normalise(question: str) -> str:
    return " ".join(question.lower().split())


class TTLCache(Generic[V]):
    def __init__(
        self, max_items: int = 512, ttl_s: float = 3600, clock: Callable[[], float] = time.monotonic
    ) -> None:
        self.max_items = max_items
        self.ttl_s = ttl_s
        self._clock = clock
        self._items: OrderedDict[str, tuple[float, V]] = OrderedDict()
        self._lock = threading.Lock()
        self.hits = 0
        self.misses = 0

    def get(self, key: str) -> V | None:
        with self._lock:
            entry = self._items.get(key)
            if entry is None or self._clock() - entry[0] > self.ttl_s:
                if entry is not None:
                    del self._items[key]
                self.misses += 1
                return None
            self._items.move_to_end(key)
            self.hits += 1
            return entry[1]

    def put(self, key: str, value: V) -> None:
        with self._lock:
            self._items[key] = (self._clock(), value)
            self._items.move_to_end(key)
            while len(self._items) > self.max_items:
                self._items.popitem(last=False)

    def __len__(self) -> int:
        return len(self._items)
