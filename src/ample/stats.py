"""Paired statistics for per-question binary outcomes.

Tests with hand-computed answers live in tests/test_stats.py.

Conventions
-----------
* ``a`` and ``b`` are equal-length sequences of 0/1 correctness, one entry per
  question, in the same question order.
* The unit of resampling is the question: a bootstrap replicate draws n
  question indices with replacement and applies the SAME indices to a and b.
"""

from __future__ import annotations

from dataclasses import dataclass
from typing import Sequence

import numpy as np
from scipy.stats import binomtest


@dataclass(frozen=True)
class PairedResult:
    n: int
    mean_a: float
    mean_b: float
    diff: float  # mean(a) - mean(b), as a proportion (not pp)
    ci_low: float
    ci_high: float
    b_only: int  # a correct, b wrong
    a_only_wrong: int  # a wrong, b correct
    mcnemar_p: float
    bootstrap_reps: int
    bootstrap_seed: int


def discordant_counts(a: Sequence[int], b: Sequence[int]) -> tuple[int, int]:
    """Return (n10, n01): questions where only a is right, and where only b is right."""
    _check(a, b)
    n10 = sum(1 for x, y in zip(a, b) if x and not y)
    n01 = sum(1 for x, y in zip(a, b) if y and not x)
    return n10, n01


def exact_mcnemar_p(n10: int, n01: int) -> float:
    """Two-sided exact McNemar p-value: binomial test of n10 out of n10+n01 at p=0.5.

    Return 1.0 when there are no discordant pairs.
    """
    n = n10 + n01
    if n == 0:
        return 1.0
    return float(min(1.0, binomtest(n10, n, 0.5, alternative="two-sided").pvalue))


def paired_bootstrap_ci(
    a: Sequence[int],
    b: Sequence[int],
    reps: int = 10_000,
    seed: int = 0,
    alpha: float = 0.05,
) -> tuple[float, float]:
    """Percentile CI for mean(a) - mean(b), resampling questions with replacement."""
    _check(a, b)
    d = np.asarray(a, dtype=float) - np.asarray(b, dtype=float)
    rng = np.random.default_rng(seed)
    idx = rng.integers(0, len(d), size=(reps, len(d)))
    means = d[idx].mean(axis=1)
    lo, hi = np.quantile(means, [alpha / 2, 1 - alpha / 2])
    return float(lo), float(hi)


def compare_paired(a: Sequence[int], b: Sequence[int], reps: int = 10_000, seed: int = 0) -> PairedResult:
    """Everything the primary endpoint needs, in one record."""
    _check(a, b)
    n = len(a)
    n10, n01 = discordant_counts(a, b)
    lo, hi = paired_bootstrap_ci(a, b, reps=reps, seed=seed)
    ma, mb = sum(a) / n, sum(b) / n
    return PairedResult(n, ma, mb, ma - mb, lo, hi, n10, n01, exact_mcnemar_p(n10, n01), reps, seed)


def recovery_harm(initial: Sequence[int], after: Sequence[int]) -> dict:
    """Recovery = wrong->right / initially wrong; harm = right->wrong / initially right.

    Return counts and denominators as well as the rates; a rate whose
    denominator is 0 is None.
    """
    _check(initial, after)
    rec = sum(1 for i, x in zip(initial, after) if not i and x)
    harm = sum(1 for i, x in zip(initial, after) if i and not x)
    wrong = sum(1 for i in initial if not i)
    right = len(initial) - wrong
    return {
        "recovered": rec,
        "initially_wrong": wrong,
        "harmed": harm,
        "initially_right": right,
        "recovery_rate": rec / wrong if wrong else None,
        "harm_rate": harm / right if right else None,
        "net": rec - harm,
    }


def _check(a: Sequence[int], b: Sequence[int]) -> None:
    if len(a) != len(b) or len(a) == 0:
        raise ValueError("paired sequences must be non-empty and of equal length")
