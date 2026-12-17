"""Regression gate: compare current retrieval metrics against a committed baseline."""

from __future__ import annotations

from collections.abc import Mapping
from dataclasses import dataclass

GATED_METRICS = ("hit@5", "recall@5", "mrr")
# A drop larger than this fails the gate. 0.034 is two questions out of 60: one flipped
# question is within run-to-run noise from library upgrades, two is a real regression.
GATE_TOLERANCE = 0.034


@dataclass(frozen=True)
class GateRow:
    metric: str
    current: float
    baseline: float
    passed: bool


def summarise(rows: list[Mapping[str, float]]) -> dict[str, float]:
    """Mean of each gated metric over per-question score dicts."""
    if not rows:
        raise ValueError("no per-question rows")
    return {m: sum(r[m] for r in rows) / len(rows) for m in GATED_METRICS}


def check(
    current: Mapping[str, float],
    baseline: Mapping[str, float],
    tolerance: float = GATE_TOLERANCE,
) -> list[GateRow]:
    """One row per gated metric; a metric passes if it is no more than `tolerance` below."""
    return [
        GateRow(m, current[m], baseline[m], current[m] >= baseline[m] - tolerance)
        for m in GATED_METRICS
    ]
