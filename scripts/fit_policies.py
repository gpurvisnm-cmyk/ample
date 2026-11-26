"""Fit all policies on dev and write results/development/policies.json.

    python scripts/fit_policies.py

Reads dev gold only. Eval data is not touched.
"""

from __future__ import annotations

import copy
import json
import random
import sys
from dataclasses import asdict
from pathlib import Path

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT / "src"))

from ample.data import read_jsonl  # noqa: E402
from ample.evaluation import score_episode  # noqa: E402
from ample.gold import gold_from_json  # noqa: E402
from ample.policies import (  # noqa: E402
    allocation_candidates,
    allocation_outcomes,
    candidate_rules,
    fit,
    fit_allocation,
    signals_of,
)

BUDGETS = (0.25, 0.5, 0.75)
NOISE_REPS = 500


def rule_dict(r) -> dict:
    d = asdict(r)
    d.pop("fallback", None)
    return d


def main() -> None:
    eps = read_jsonl(ROOT / "results/development/episodes.jsonl")
    gold = {g["qid"]: gold_from_json(g) for g in read_jsonl(ROOT / "data/work/gold/dev.jsonl")}
    scores = {ep["qid"]: score_episode(ep, gold[ep["qid"]]) for ep in eps}
    n = len(eps)
    out: dict = {"n": n, "split": "dev"}

    out["arm_em"] = {a: sum(scores[q][a]["em"] for q in scores) / n for a in ("retain", "fresh", "reconsider", "retrieve")}

    # Allocation (primary)
    alloc = {}
    for fam in ("confidence", "combined"):
        table = {
            r.name(): {b: sum(allocation_outcomes(r, eps, scores, b)) / n for b in BUDGETS}
            for r in allocation_candidates(fam)
        }
        best = fit_allocation(fam, eps, scores, 0.5)
        alloc[fam] = {"chosen": rule_dict(best), "chosen_name": best.name(), "dev_em_by_rule": table}
    out["allocation"] = alloc
    gap = alloc["combined"]["dev_em_by_rule"][alloc["combined"]["chosen_name"]][0.5] - alloc["confidence"]["dev_em_by_rule"][alloc["confidence"]["chosen_name"]][0.5]
    out["allocation_dev_gap_50"] = gap

    # Noise check: shuffle sufficiency across questions, refit both families.
    rng = random.Random(20261126)
    null_gaps = []
    conf_best = alloc["confidence"]["dev_em_by_rule"][alloc["confidence"]["chosen_name"]][0.5]
    for _ in range(NOISE_REPS):
        perm = [ep["sufficiency"]["score"] for ep in eps]
        rng.shuffle(perm)
        sh = copy.deepcopy(eps)
        for ep, s in zip(sh, perm):
            ep["sufficiency"]["score"] = s
        b = fit_allocation("combined", sh, scores, 0.5)
        null_gaps.append(sum(allocation_outcomes(b, sh, scores, 0.5)) / n - conf_best)
    null_gaps.sort()
    out["noise_check"] = {
        "reps": NOISE_REPS,
        "null_gap_mean": sum(null_gaps) / len(null_gaps),
        "null_gap_q95": null_gaps[int(0.95 * len(null_gaps))],
        "share_null_ge_observed": sum(g >= gap for g in null_gaps) / len(null_gaps),
    }

    # Forced choice (secondary)
    conf_rule = fit("confidence", eps, scores)
    fc = {"confidence": conf_rule}
    fc["sufficiency"] = fit("sufficiency", eps, scores, fallback=conf_rule)
    fc["combined"] = fit("combined", eps, scores, fallback=conf_rule)
    out["forced_choice"] = {
        fam: {
            "chosen": rule_dict(r),
            "n_rules": len(candidate_rules(fam)),
            "dev_em": sum(scores[ep["qid"]][r.decide(signals_of(ep))]["em"] for ep in eps) / n,
        }
        for fam, r in fc.items()
    }
    # Best fixed arm on dev (secondary comparator)
    out["best_fixed_arm_dev"] = max(out["arm_em"], key=lambda a: (out["arm_em"][a], a == "retain"))

    path = ROOT / "results/development/policies.json"
    path.write_text(json.dumps(out, indent=2, sort_keys=True) + "\n")
    print(json.dumps(out, indent=2, sort_keys=True))


if __name__ == "__main__":
    main()
