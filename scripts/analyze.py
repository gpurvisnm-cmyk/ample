"""Frozen analysis. Writes results/<dir>/analysis.json.

    python scripts/analyze.py development dev     # dry run
    python scripts/analyze.py evaluation eval     # confirmatory (after freeze)

Policies come from results/development/policies.json and are never refit here.
"""

from __future__ import annotations

import csv
import json
import math
import sys
from pathlib import Path

import numpy as np

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT / "src"))

from ample.data import read_jsonl  # noqa: E402
from ample.evaluation import score_episode  # noqa: E402
from ample.gold import gold_from_json  # noqa: E402
from ample.policies import AllocationRule, ThresholdRule, allocation_outcomes, signals_of  # noqa: E402
from ample.stats import compare_paired, paired_bootstrap_ci, recovery_harm  # noqa: E402

ARMS = ("retain", "fresh", "reconsider", "retrieve")
BUDGETS = (0.25, 0.5, 0.75, 1.0)
REPS, SEED = 10_000, 20261126
GROUPS = {"0-1": (0, 1), "2-3": (2, 3), "4": (4,)}


def auroc(score: list[float], label: list[int]) -> float | None:
    """P(score of a positive > score of a negative), ties count 1/2."""
    pos = [s for s, y in zip(score, label) if y]
    neg = [s for s, y in zip(score, label) if not y]
    if not pos or not neg:
        return None
    wins = sum((p > q) + 0.5 * (p == q) for p in pos for q in neg)
    return wins / (len(pos) * len(neg))


def pr(res) -> dict:
    return {k: getattr(res, k) for k in res.__dataclass_fields__}


def weighted_kappa(a: list[int], b: list[int], k: int = 5) -> float:
    o = np.zeros((k, k))
    for x, y in zip(a, b):
        o[x, y] += 1
    w = np.array([[(i - j) ** 2 for j in range(k)] for i in range(k)]) / (k - 1) ** 2
    e = np.outer(o.sum(1), o.sum(0)) / o.sum()
    return float(1 - (w * o).sum() / (w * e).sum())


def main() -> None:
    out_dir, split = sys.argv[1], sys.argv[2]
    eps = read_jsonl(ROOT / "results" / out_dir / "episodes.jsonl")
    gold = {g["qid"]: gold_from_json(g) for g in read_jsonl(ROOT / "data/work/gold" / f"{split}.jsonl")}
    pol = json.loads((ROOT / "results/development/policies.json").read_text())
    sc = {ep["qid"]: score_episode(ep, gold[ep["qid"]]) for ep in eps}
    qids = [ep["qid"] for ep in eps]
    n = len(eps)
    em = {a: [sc[q][a]["em"] for q in qids] for a in ARMS}
    f1 = {a: [sc[q][a]["f1"] for q in qids] for a in ARMS}
    A: dict = {"split": split, "n": n, "bootstrap": {"reps": REPS, "seed": SEED}}

    A["arms"] = {
        a: {"em": sum(em[a]) / n, "f1": sum(f1[a]) / n, **({} if a == "retain" else recovery_harm(em["retain"], em[a]))}
        for a in ARMS
    }
    A["oracle_all_arms_em"] = sum(max(sc[q][a]["em"] for a in ARMS) for q in qids) / n
    A["by_qtype"] = {
        t: {a: sum(sc[q][a]["em"] for q in qids if sc[q]["qtype"] == t) / max(1, sum(sc[q]["qtype"] == t for q in qids)) for a in ARMS}
        | {"n": sum(sc[q]["qtype"] == t for q in qids)}
        for t in sorted({sc[q]["qtype"] for q in qids})
    }

    # ---- Allocation (primary at 0.5)
    conf_rule = AllocationRule(**pol["allocation"]["confidence"]["chosen"])
    comb_rule = AllocationRule(**pol["allocation"]["combined"]["chosen"])
    gain = [r - i for r, i in zip(em["retrieve"], em["retain"])]
    alloc = {}
    for b in BUDGETS:
        k = math.ceil(b * n)
        c = allocation_outcomes(conf_rule, eps, sc, b)
        m = allocation_outcomes(comb_rule, eps, sc, b)
        order = sorted(range(n), key=lambda i: -gain[i])
        oracle = sum(em["retain"]) + sum(max(0, gain[i]) for i in order[:k])
        random_exp = sum(em["retain"]) + (k / n) * sum(gain)
        alloc[str(b)] = {
            "k": k,
            "combined_em": sum(m) / n,
            "confidence_em": sum(c) / n,
            "oracle_em": oracle / n,
            "random_expected_em": random_exp / n,
            "combined_minus_confidence": pr(compare_paired(m, c, reps=REPS, seed=SEED)),
            "combined_f1": sum(allocation_outcomes(comb_rule, eps, sc, b, "f1")) / n,
            "confidence_f1": sum(allocation_outcomes(conf_rule, eps, sc, b, "f1")) / n,
        }
    A["allocation"] = {"rules": {"confidence": conf_rule.name(), "combined": comb_rule.name()}, "by_budget": alloc}
    A["primary"] = alloc["0.5"]["combined_minus_confidence"]

    # ---- Forced choice (secondary)
    fc = pol["forced_choice"]
    conf_fc = ThresholdRule(**fc["confidence"]["chosen"])
    fc_out = {}
    for fam in ("confidence", "sufficiency", "combined"):
        r = ThresholdRule(**fc[fam]["chosen"], fallback=None if fam == "confidence" else conf_fc)
        fc_out[fam] = [sc[ep["qid"]][r.decide(signals_of(ep))]["em"] for ep in eps]
    A["forced_choice"] = {
        "em": {k: sum(v) / n for k, v in fc_out.items()},
        "combined_minus_confidence": pr(compare_paired(fc_out["combined"], fc_out["confidence"], reps=REPS, seed=SEED)),
        "sufficiency_minus_confidence": pr(compare_paired(fc_out["sufficiency"], fc_out["confidence"], reps=REPS, seed=SEED)),
        "combined_minus_always_retrieve": pr(compare_paired(fc_out["combined"], em["retrieve"], reps=REPS, seed=SEED)),
    }
    A["retrieve_vs_retain"] = pr(compare_paired(em["retrieve"], em["retain"], reps=REPS, seed=SEED))
    A["retrieve_vs_reconsider"] = pr(compare_paired(em["retrieve"], em["reconsider"], reps=REPS, seed=SEED))

    # ---- H2: retrieve - reconsider by sufficiency group
    suf = [ep["sufficiency"]["score"] for ep in eps]
    h2 = {}
    for g, vals in GROUPS.items():
        idx = [i for i, s in enumerate(suf) if s in vals]
        if not idx:
            continue
        a = [em["retrieve"][i] for i in idx]
        b_ = [em["reconsider"][i] for i in idx]
        r_ = [em["retain"][i] for i in idx]
        lo, hi = paired_bootstrap_ci(a, b_, reps=REPS, seed=SEED)
        lo2, hi2 = paired_bootstrap_ci(a, r_, reps=REPS, seed=SEED)
        h2[g] = {
            "n": len(idx),
            "retain_em": sum(r_) / len(idx),
            "reconsider_em": sum(b_) / len(idx),
            "retrieve_em": sum(a) / len(idx),
            "T_mean": (sum(a) - sum(b_)) / len(idx),
            "T_ci": [lo, hi],
            "retrieve_minus_retain": (sum(a) - sum(r_)) / len(idx),
            "retrieve_minus_retain_ci": [lo2, hi2],
        }
    # Contrast low (0-1) minus high (4), bootstrap within groups independently by question.
    lo_idx = [i for i, s in enumerate(suf) if s in GROUPS["0-1"]]
    hi_idx = [i for i, s in enumerate(suf) if s in GROUPS["4"]]
    if lo_idx and hi_idx:
        T = np.array(em["retrieve"]) - np.array(em["reconsider"])
        rng = np.random.default_rng(SEED)
        d = [T[rng.choice(lo_idx, len(lo_idx))].mean() - T[rng.choice(hi_idx, len(hi_idx))].mean() for _ in range(REPS)]
        h2["contrast_low_minus_high"] = {
            "mean": float(T[lo_idx].mean() - T[hi_idx].mean()),
            "ci": [float(np.quantile(d, 0.025)), float(np.quantile(d, 0.975))],
        }
    h2["n_missing_sufficiency"] = sum(s is None for s in suf)
    A["h2"] = h2

    # ---- Predictive vs prescriptive (AUROC, higher = signal flags the positive class)
    conf = [-1 if ep["initial"]["confidence"] is None else ep["initial"]["confidence"] for ep in eps]
    lp = [-1e9 if ep["initial"]["answer_logprob"] is None else ep["initial"]["answer_logprob"] for ep in eps]
    sneg = [-(s if s is not None else 0) for s in suf]
    wrong = [1 - x for x in em["retain"]]
    disc = [i for i in range(n) if em["retrieve"][i] != em["retain"][i]]
    helped = [int(gain[i] > 0) for i in disc]
    A["auroc"] = {
        "initial_wrong": {
            "low_sufficiency": auroc(sneg, wrong),
            "low_confidence": auroc([-c for c in conf], wrong),
            "low_logprob": auroc([-x for x in lp], wrong),
        },
        "retrieve_helps_among_discordant": {
            "n_discordant": len(disc),
            "n_helped": sum(helped),
            "low_sufficiency": auroc([sneg[i] for i in disc], helped),
            "low_confidence": auroc([-conf[i] for i in disc], helped),
            "low_logprob": auroc([-lp[i] for i in disc], helped),
        },
    }
    # ---- Calibration
    cs = [(c / 100, y) for c, y in zip(conf, em["retain"]) if c >= 0]
    A["calibration"] = {
        "brier": sum((p - y) ** 2 for p, y in cs) / len(cs),
        "share_conf_100": sum(c == 100 for c in conf) / n,
        "mean_conf": sum(p for p, _ in cs) / len(cs),
        "accuracy": sum(em["retain"]) / n,
        "bins": {
            b: {"n": len(v), "acc": (sum(v) / len(v)) if v else None}
            for b, v in {
                "<70": [y for c, y in zip(conf, em["retain"]) if c < 70],
                "70-89": [y for c, y in zip(conf, em["retain"]) if 70 <= c < 90],
                "90-99": [y for c, y in zip(conf, em["retain"]) if 90 <= c < 100],
                "100": [y for c, y in zip(conf, em["retain"]) if c == 100],
            }.items()
        },
    }
    A["sufficiency_distribution"] = {str(k): suf.count(k) for k in (0, 1, 2, 3, 4, None)}

    # ---- Cost
    steps = ("initial", "sufficiency", "fresh", "reconsider", "retrieve")
    A["cost"] = {
        s: {
            k: float(np.mean([ep["cost"][s][k] for ep in eps if ep["cost"][s][k] is not None]))
            for k in ("prompt_tokens", "gen_tokens", "wall_s")
        }
        for s in steps
    }

    # ---- Retrieval audit
    A["retrieval"] = {
        "initial_full_recall": sum(sc[q]["retrieval_audit"]["initial"]["paragraph_recall"] == 1 for q in qids) / n,
        "after_full_recall": sum(sc[q]["retrieval_audit"]["after_additional"]["paragraph_recall"] == 1 for q in qids) / n,
        "additional_adds_gold": sum(sc[q]["retrieval_audit"]["additional_adds_gold"] for q in qids) / n,
    }

    # ---- Second-model agreement (dev only; language-model ratings, not human)
    if split == "dev":
        p = ROOT / "annotation/sufficiency_annotations_lm.csv"
        rows = list(csv.DictReader(p.open()))
        by = {ep["qid"]: ep["sufficiency"]["score"] for ep in eps}
        pairs = [(int(r["score_0_4"]), by[r["qid"]]) for r in rows if by.get(r["qid"]) is not None]
        cm = [[0] * 5 for _ in range(5)]
        for a, b in pairs:
            cm[a][b] += 1
        A["ai_annotation_agreement"] = {
            "note": "Second language-model rater vs Qwen scorer. Not a human rater.",
            "n": len(pairs),
            "quadratic_kappa": weighted_kappa([a for a, _ in pairs], [b for _, b in pairs]),
            "exact_agreement": sum(a == b for a, b in pairs) / len(pairs),
            "within_1": sum(abs(a - b) <= 1 for a, b in pairs) / len(pairs),
            "confusion_rows_ai_cols_model": cm,
            "disagreements_ge2": [r["item"] for r in rows if by.get(r["qid"]) is not None and abs(int(r["score_0_4"]) - by[r["qid"]]) >= 2],
        }

    path = ROOT / "results" / out_dir / "analysis.json"
    path.write_text(json.dumps(A, indent=2, sort_keys=True, default=float) + "\n")
    print(f"wrote {path}")
    pm = A["primary"]
    print(f"primary @50%: combined {pm['mean_a']:.3f} vs confidence {pm['mean_b']:.3f}  diff {pm['diff']*100:+.1f} pp  "
          f"CI [{pm['ci_low']*100:+.1f}, {pm['ci_high']*100:+.1f}]  discordant {pm['b_only']}/{pm['a_only_wrong']}  p={pm['mcnemar_p']:.3f}")


if __name__ == "__main__":
    main()
