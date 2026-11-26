"""Synthetic checks for ample.policies (no real data, no gold)."""

from ample.policies import (
    AllocationRule,
    Signals,
    ThresholdRule,
    allocation_candidates,
    candidate_rules,
    fit,
    fit_allocation,
)


def test_grid_sizes():
    assert len(candidate_rules("confidence")) == 14
    assert len(candidate_rules("sufficiency")) == 8
    assert len(candidate_rules("combined")) == 56
    assert len(allocation_candidates("confidence")) == len(allocation_candidates("combined")) == 4


def test_threshold_directions_and_missing():
    r = ThresholdRule("confidence", tau_c=80)
    assert r.decide(Signals(50, 4)) == "retrieve"
    assert r.decide(Signals(90, 0)) == "reconsider"
    assert r.decide(Signals(None, 4)) == "retrieve"  # missing = lowest confidence
    assert ThresholdRule("confidence", tau_c=80, flipped=True).decide(Signals(50, 4)) == "reconsider"
    fb = ThresholdRule("confidence", tau_c=80)
    s = ThresholdRule("sufficiency", tau_s=1, fallback=fb)
    assert s.decide(Signals(90, None)) == "reconsider"  # defers to confidence rule
    c_and = ThresholdRule("combined", tau_c=80, tau_s=1, op="and")
    assert c_and.decide(Signals(50, 2)) == "reconsider"
    assert ThresholdRule("combined", tau_c=80, tau_s=1, op="or").decide(Signals(50, 2)) == "retrieve"


def _eps(sigs):
    return [
        {"qid": f"q{i}", "initial": {"confidence": c, "answer_logprob": lp}, "sufficiency": {"score": s}}
        for i, (c, s, lp) in enumerate(sigs)
    ]


def test_allocation_selects_lowest_need_and_exact_budget():
    eps = _eps([(100, 4, -0.1), (100, 1, -0.2), (40, 4, -3.0), (90, 0, -0.5)])
    from ample.policies import signals_of

    qids = [e["qid"] for e in eps]
    sig = [signals_of(e) for e in eps]
    assert AllocationRule("confidence", "lex").select(qids, sig, 0.5) == {"q2", "q3"}
    assert AllocationRule("combined", "lex").select(qids, sig, 0.5) == {"q1", "q3"}
    for r in allocation_candidates("confidence") + allocation_candidates("combined"):
        assert len(r.select(qids, sig, 0.5)) == 2
        assert len(r.select(qids, sig, 0.75)) == 3


def test_missing_sufficiency_uses_confidence_component():
    eps = _eps([(10, None, -5.0), (100, 4, -0.1), (100, 3, -0.1), (100, 4, -0.2)])
    from ample.policies import signals_of

    sel = AllocationRule("combined", "lex").select([e["qid"] for e in eps], [signals_of(e) for e in eps], 0.25)
    assert sel == {"q0"}  # lowest confidence, so its imputed sufficiency rank is lowest too


def test_fit_uses_scores_only_for_choice():
    eps = _eps([(100, 1, -0.1), (100, 4, -0.1), (30, 4, -2.0), (100, 4, -0.1)])
    # Retrieval helps only q0 (low sufficiency, high confidence).
    scores = {
        e["qid"]: {
            "retain": {"em": 0, "f1": 0.0} if e["qid"] == "q0" else {"em": 1, "f1": 1.0},
            "retrieve": {"em": 1, "f1": 1.0},
            "reconsider": {"em": 0, "f1": 0.0} if e["qid"] == "q0" else {"em": 1, "f1": 1.0},
        }
        for e in eps
    }
    assert fit_allocation("combined", eps, scores, 0.25).family == "combined"
    r = fit("sufficiency", eps, scores)
    assert r.decide(Signals(100, 1)) == "retrieve"
