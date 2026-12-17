"""Uncertainty for small eval sets: percentile bootstrap CIs and paired comparisons.

With ~60 questions, one question is ~1.7 points of Hit@k. Reporting a mean without an
interval invites reading noise as signal, so every headline number gets a 95% CI and
every "A beats B" claim gets a *paired* bootstrap (both systems resampled on the same
questions), which is far tighter than comparing two independent CIs.
"""

from __future__ import annotations

from collections.abc import Sequence
from dataclasses import dataclass

import numpy as np


@dataclass(frozen=True)
class Interval:
    mean: float
    low: float
    high: float

    def __str__(self) -> str:
        return f"{self.mean:.3f} [{self.low:.3f}, {self.high:.3f}]"


def bootstrap_ci(
    values: Sequence[float], n_resamples: int = 10_000, alpha: float = 0.05, seed: int = 0
) -> Interval:
    """Percentile bootstrap CI for the mean of per-question scores."""
    x = np.asarray(values, dtype=float)
    if x.size == 0:
        raise ValueError("no values")
    rng = np.random.default_rng(seed)
    idx = rng.integers(0, x.size, size=(n_resamples, x.size))
    means = x[idx].mean(axis=1)
    low, high = np.quantile(means, [alpha / 2, 1 - alpha / 2])
    return Interval(float(x.mean()), float(low), float(high))


@dataclass(frozen=True)
class PairedDiff:
    diff: Interval  # mean of (a - b) with its CI
    p_value: float  # two-sided bootstrap p-value for "no difference"
    wins: int  # questions where a > b
    losses: int  # questions where a < b

    @property
    def significant(self) -> bool:
        return self.diff.low > 0 or self.diff.high < 0


def paired_bootstrap(
    a: Sequence[float],
    b: Sequence[float],
    n_resamples: int = 10_000,
    alpha: float = 0.05,
    seed: int = 0,
) -> PairedDiff:
    """Compare two systems scored on the same questions (a[i] and b[i] are one question)."""
    xa, xb = np.asarray(a, dtype=float), np.asarray(b, dtype=float)
    if xa.shape != xb.shape:
        raise ValueError("a and b must score the same questions")
    d = xa - xb
    ci = bootstrap_ci(d, n_resamples, alpha, seed)
    rng = np.random.default_rng(seed + 1)
    idx = rng.integers(0, d.size, size=(n_resamples, d.size))
    boot = d[idx].mean(axis=1)
    # Share of resampled means on the other side of zero, doubled (two-sided).
    if d.mean() == 0:
        p = 1.0
    else:
        p = float(min(1.0, 2 * np.mean(boot <= 0 if d.mean() > 0 else boot >= 0)))
    return PairedDiff(ci, p, int((d > 0).sum()), int((d < 0).sum()))
