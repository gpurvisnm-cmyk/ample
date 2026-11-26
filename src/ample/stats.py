"""Paired statistics for per-question binary outcomes.

Tests with hand-computed answers live in tests/test_stats.py and are
skipped until a function stops raising NotImplementedError.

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
    raise NotImplementedError


def exact_mcnemar_p(n10: int, n01: int) -> float:
    """Two-sided exact McNemar p-value: binomial test of n10 out of n10+n01 at p=0.5.

    Return 1.0 when there are no discordant pairs.
    """
    raise NotImplementedError


def paired_bootstrap_ci(
    a: Sequence[int],
    b: Sequence[int],
    reps: int = 10_000,
    seed: int = 0,
    alpha: float = 0.05,
) -> tuple[float, float]:
    """Percentile CI for mean(a) - mean(b), resampling questions with replacement."""
    raise NotImplementedError


def compare_paired(a: Sequence[int], b: Sequence[int], reps: int = 10_000, seed: int = 0) -> PairedResult:
    """Everything the primary endpoint needs, in one record."""
    raise NotImplementedError


def recovery_harm(initial: Sequence[int], after: Sequence[int]) -> dict:
    """Recovery = wrong->right / initially wrong; harm = right->wrong / initially right.

    Return counts and denominators as well as the rates; a rate whose
    denominator is 0 is None.
    """
    raise NotImplementedError
