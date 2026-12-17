"""Choosing the retrieval-side abstention cutoff from labelled questions.

Each row is (top dense similarity, is_answerable). The rule: the highest cutoff that
still keeps at least `min_keep` of answerable questions, because a wrong abstention on
an answerable question costs more than one LLM call on an unanswerable one (which the
model can still decline).
"""

from __future__ import annotations

import math
import random

Row = tuple[float, bool]


def stratified_split(questions: list[dict], seed: int) -> tuple[list[dict], list[dict]]:
    """Halve answerable and unanswerable questions separately, deterministically."""
    rng = random.Random(seed)
    tune: list[dict] = []
    test: list[dict] = []
    answerable = [q for q in questions if q["relevant"]]
    unanswerable = [q for q in questions if not q["relevant"]]
    for group in (answerable, unanswerable):
        group = group[:]
        rng.shuffle(group)
        half = len(group) // 2
        tune += group[:half]
        test += group[half:]
    return tune, test


def rates(rows: list[Row], cutoff: float) -> tuple[float, float]:
    """(share of answerable kept, share of unanswerable caught). NaN when a class is empty."""
    ans = [s for s, a in rows if a]
    una = [s for s, a in rows if not a]
    kept = sum(s >= cutoff for s in ans) / len(ans) if ans else math.nan
    caught = sum(s < cutoff for s in una) / len(una) if una else math.nan
    return kept, caught


def choose_cutoff(rows: list[Row], min_keep: float) -> float:
    """Highest observed similarity that keeps >= min_keep of answerable rows (0.0 if none)."""
    best = 0.0
    for c in sorted({s for s, _ in rows}):
        kept, _ = rates(rows, c)
        if kept >= min_keep:
            best = c
    return best
