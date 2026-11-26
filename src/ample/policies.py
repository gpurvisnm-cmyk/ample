"""Routing policies.

A policy maps one episode's deployable signals to an arm name. It may read
only: initial confidence, sufficiency score, and the cheap retrieval
diagnostics. It must never read correctness or gold data.

Rule families are fixed in PROTOCOL.md §9. Fitting picks one rule per family
by dev EM, with the tie-break order given there.
"""

from __future__ import annotations

from dataclasses import dataclass
from typing import Literal

Arm = Literal["retain", "fresh", "reconsider", "retrieve"]


@dataclass(frozen=True)
class Signals:
    confidence: int | None  # 0-100, None if the initial call failed
    sufficiency: int | None  # 0-4, None if the diagnostic failed


@dataclass(frozen=True)
class ThresholdRule:
    """retrieve if <signal> <= / < threshold (or the flipped direction), else reconsider."""

    family: str  # "confidence" | "sufficiency" | "combined"
    tau_c: int | None = None
    tau_s: int | None = None
    op: str | None = None  # "or" | "and" for the combined family
    flipped: bool = False

    def decide(self, s: Signals) -> Arm:
        raise NotImplementedError


def candidate_rules(family: str) -> list[ThresholdRule]:
    """Enumerate the predetermined grid for a family (PROTOCOL.md §9)."""
    raise NotImplementedError


def fit(family: str, episodes: list[dict], scores: dict[str, dict]) -> ThresholdRule:
    """Pick the rule with the best dev EM; break ties per PROTOCOL.md §9."""
    raise NotImplementedError
