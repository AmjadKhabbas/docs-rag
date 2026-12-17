from docs_rag.generation.cache import TTLCache, normalise


def test_normalise_folds_case_and_whitespace():
    assert normalise("  How do I add  CORS? ") == normalise("how do i add cors?")


def test_ttl_expiry_and_lru_eviction():
    now = [0.0]
    cache: TTLCache[str] = TTLCache(max_items=2, ttl_s=10, clock=lambda: now[0])
    cache.put("a", "A")
    cache.put("b", "B")
    assert cache.get("a") == "A"  # touch a: b is now least recently used
    cache.put("c", "C")
    assert cache.get("b") is None and cache.get("a") == "A" and cache.get("c") == "C"
    now[0] = 11
    assert cache.get("a") is None and len(cache) == 1
    assert (cache.hits, cache.misses) == (3, 2)
