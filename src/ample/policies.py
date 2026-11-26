"""Routing and budget-allocation policies.

The rule families below were written and committed before any dev outcome
was scored.

A policy reads only deployable signals: initial verbalized confidence, the
initial answer's log-probability, and the sufficiency score. It never reads
correctness or gold data. ``fit`` receives per-question scores separately and
uses them only to choose among the predetermined rules.

Two kinds of policy:

* ``ThresholdRule``: PROTOCOL §9 forced choice between retrieve and reconsider
  (secondary endpoint since A4).
* ``AllocationRule``: PROTOCOL §9a budget allocation (primary since A4). Each
  question gets a priority; the ceil(budget * n) highest-priority questions are
  retrieved and the rest retain their initial answer.
"""

from __future__ import annotations

import hashlib
import math
from dataclasses import dataclass, field
from typing import Literal, Sequence

import numpy as np
from scipy.stats import rankdata

Arm = Literal["retain", "fresh", "reconsider", "retrieve"]

TAU_C = (50, 60, 70, 80, 90, 95, 100)
TAU_S = (0, 1, 2, 3)


@dataclass(frozen=True)
class Signals:
    confidence: int | None  # 0-100, None if the initial call failed
    sufficiency: int | None  # 0-4, None if the diagnostic failed
    logprob: float | None = None  # sum log-prob of the initial answer span


def signals_of(ep: dict) -> Signals:
    return Signals(
        confidence=ep["initial"]["confidence"],
        sufficiency=ep["sufficiency"]["score"],
        logprob=ep["initial"].get("answer_logprob"),
    )


# --------------------------------------------------------------------------
# §9 forced choice (secondary)
# --------------------------------------------------------------------------


@dataclass(frozen=True)
class ThresholdRule:
    """Retrieve when the condition holds, otherwise reconsider.

    confidence:  conf < tau_c          (flipped: conf >= tau_c)
    sufficiency: score <= tau_s        (flipped: score > tau_s)
    combined:    (score <= tau_s) op (conf < tau_c), op in {or, and}

    Missing confidence counts as the lowest confidence (-1). Missing
    sufficiency defers to ``fallback`` (the fitted confidence-only rule), as
    PROTOCOL §7 requires; without a fallback it is treated as score 0.
    """

    family: str  # "confidence" | "sufficiency" | "combined"
    tau_c: int | None = None
    tau_s: int | None = None
    op: str | None = None
    flipped: bool = False
    fallback: "ThresholdRule | None" = field(default=None, compare=False)

    def decide(self, s: Signals) -> Arm:
        conf = -1 if s.confidence is None else s.confidence
        if self.family != "confidence" and s.sufficiency is None and self.fallback is not None:
            return self.fallback.decide(s)
        suf = 0 if s.sufficiency is None else s.sufficiency
        if self.family == "confidence":
            cond = conf < self.tau_c
        elif self.family == "sufficiency":
            cond = suf <= self.tau_s
        elif self.family == "combined":
            a, b = suf <= self.tau_s, conf < self.tau_c
            cond = (a or b) if self.op == "or" else (a and b)
        else:
            raise ValueError(self.family)
        if self.flipped:
            cond = not cond
        return "retrieve" if cond else "reconsider"


def candidate_rules(family: str) -> list[ThresholdRule]:
    """Predetermined grid (PROTOCOL §9), listed in a-priori preference order:
    the a-priori direction first, then smaller thresholds first."""
    if family == "confidence":
        return [ThresholdRule("confidence", tau_c=t, flipped=f) for f in (False, True) for t in TAU_C]
    if family == "sufficiency":
        return [ThresholdRule("sufficiency", tau_s=t, flipped=f) for f in (False, True) for t in TAU_S]
    if family == "combined":
        return [
            ThresholdRule("combined", tau_c=tc, tau_s=ts, op=op)
            for op in ("or", "and")
            for ts in TAU_S
            for tc in TAU_C
        ]
    raise ValueError(family)


def _best(rules: Sequence, value) -> object:
    """Max of (EM, F1); ties go to the earliest rule in the predetermined order."""
    best, best_key = None, None
    for r in rules:
        key = value(r)
        if best_key is None or key > best_key:
            best, best_key = r, key
    return best


def fit(
    family: str,
    episodes: list[dict],
    scores: dict[str, dict],
    fallback: ThresholdRule | None = None,
) -> ThresholdRule:
    """Pick the rule with the best dev EM; ties: dev F1, then a-priori order."""

    def value(rule: ThresholdRule):
        em = f1 = 0.0
        for ep in episodes:
            arm = rule.decide(signals_of(ep))
            em += scores[ep["qid"]][arm]["em"]
            f1 += scores[ep["qid"]][arm]["f1"]
        return (em, f1)

    rules = [ThresholdRule(r.family, r.tau_c, r.tau_s, r.op, r.flipped, fallback) for r in candidate_rules(family)]
    return _best(rules, value)


# --------------------------------------------------------------------------
# §9a budget allocation (primary)
# --------------------------------------------------------------------------


def _tiebreak(qid: str) -> int:
    return int(hashlib.sha256(qid.encode()).hexdigest()[:12], 16)


def _need_rank(values: Sequence[float | None]) -> np.ndarray:
    """Normalized rank in [0, 1] where 0 = lowest value = most in need.

    Missing values are treated as the lowest (most in need). Ties get the
    average rank.
    """
    v = np.array([-math.inf if x is None else float(x) for x in values])
    if len(v) == 1:
        return np.zeros(1)
    return (rankdata(v, method="average") - 1) / (len(v) - 1)


@dataclass(frozen=True)
class AllocationRule:
    """Priority = weighted need-ranks; lower priority value is retrieved first.

    family "confidence":
      kind "lex":  verbalized confidence, ties by log-prob
      kind "avg":  w * rank(verbalized) + (1 - w) * rank(log-prob), w in {0, .5, 1}
    family "combined" (confidence component = the "lex" confidence order):
      kind "lex":  sufficiency, ties by the confidence component
      kind "avg":  w * rank(sufficiency) + (1 - w) * rank(confidence), w in {.25, .5, .75}

    Missing sufficiency: that question's sufficiency rank is replaced by its
    confidence rank (it gets the confidence-only priority component, §9a).
    Remaining ties: sha256(qid).
    """

    family: str
    kind: str
    w: float | None = None

    def name(self) -> str:
        return f"{self.family}:{self.kind}" + ("" if self.w is None else f":w={self.w}")

    def priorities(self, sig: Sequence[Signals]) -> np.ndarray:
        r_v = _need_rank([s.confidence for s in sig])
        r_l = _need_rank([s.logprob for s in sig])
        # Confidence "lex" component as a single rank: verbalized, ties by log-prob.
        r_conf = _need_rank(list(r_v + 1e-6 * r_l))
        if self.family == "confidence":
            if self.kind == "lex":
                return r_conf
            return self.w * r_v + (1 - self.w) * r_l
        if self.family == "combined":
            r_s = _need_rank([s.sufficiency for s in sig])
            missing = np.array([s.sufficiency is None for s in sig])
            # Missing values were ranked lowest; substitute the confidence rank.
            r_s = np.where(missing, r_conf, r_s)
            if self.kind == "lex":
                return r_s + 1e-6 * r_conf
            return self.w * r_s + (1 - self.w) * r_conf
        raise ValueError(self.family)

    def select(self, qids: Sequence[str], sig: Sequence[Signals], budget: float) -> set[str]:
        k = math.ceil(budget * len(qids))
        p = self.priorities(sig)
        order = sorted(range(len(qids)), key=lambda i: (round(float(p[i]), 12), _tiebreak(qids[i])))
        return {qids[i] for i in order[:k]}


def allocation_candidates(family: str) -> list[AllocationRule]:
    """Predetermined families, 4 rules each, in a-priori preference order."""
    if family == "confidence":
        return [
            AllocationRule("confidence", "lex"),
            AllocationRule("confidence", "avg", 0.5),
            AllocationRule("confidence", "avg", 1.0),
            AllocationRule("confidence", "avg", 0.0),
        ]
    if family == "combined":
        return [
            AllocationRule("combined", "lex"),
            AllocationRule("combined", "avg", 0.5),
            AllocationRule("combined", "avg", 0.75),
            AllocationRule("combined", "avg", 0.25),
        ]
    raise ValueError(family)


def allocation_outcomes(
    rule: AllocationRule, episodes: list[dict], scores: dict[str, dict], budget: float, metric: str = "em"
) -> list[float]:
    """Per-question outcome (in episode order): retrieve if selected, else retain."""
    qids = [ep["qid"] for ep in episodes]
    chosen = rule.select(qids, [signals_of(ep) for ep in episodes], budget)
    return [scores[q]["retrieve" if q in chosen else "retain"][metric] for q in qids]


def fit_allocation(family: str, episodes: list[dict], scores: dict[str, dict], budget: float = 0.5) -> AllocationRule:
    """Best dev EM at the budget; ties: dev F1, then a-priori order."""
    return _best(
        allocation_candidates(family),
        lambda r: (
            sum(allocation_outcomes(r, episodes, scores, budget, "em")),
            sum(allocation_outcomes(r, episodes, scores, budget, "f1")),
        ),
    )
