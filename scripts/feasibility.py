"""Score the pilot and evaluate the pre-committed feasibility gate.

    python scripts/feasibility.py results/pilot pilot
"""

from __future__ import annotations

import json
import statistics
import sys
from collections import Counter
from pathlib import Path

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT / "src"))

from ample.data import read_jsonl  # noqa: E402
from ample.evaluation import score_episode  # noqa: E402
from ample.gold import gold_from_json  # noqa: E402

ARMS = ("retain", "fresh", "reconsider", "retrieve")
STEPS = ("initial", "sufficiency", "fresh", "reconsider", "retrieve")
REMAINING_QUESTIONS = 240


def main() -> None:
    out = ROOT / sys.argv[1]
    split = sys.argv[2]
    episodes = read_jsonl(out / "episodes.jsonl")
    gold = {g["qid"]: gold_from_json(g) for g in read_jsonl(ROOT / "data/work/gold" / f"{split}.jsonl")}
    calls = {}
    for r in read_jsonl(out / "calls.jsonl"):
        calls[(r["qid"], r["step"])] = r  # last record wins
    n = len(episodes)

    scored = [score_episode(ep, gold[ep["qid"]]) for ep in episodes]
    by_q = {s["qid"]: s for s in scored}

    # ---- reliability
    statuses = Counter(calls[(ep["qid"], s)]["status"] for ep in episodes for s in STEPS)
    n_calls = sum(statuses.values())
    infra_exhausted = statuses.get("infra_error", 0)
    retried = sum(
        len(calls[(ep["qid"], s)]["attempts"]) > 1 for ep in episodes for s in STEPS
    )

    # ---- accuracy per arm
    em = {a: [by_q[ep["qid"]][a]["em"] for ep in episodes] for a in ARMS}
    f1 = {a: [by_q[ep["qid"]][a]["f1"] for ep in episodes] for a in ARMS}
    acc = {a: sum(v) / n for a, v in em.items()}
    best_fixed = max(acc.values())
    oracle = sum(max(by_q[ep["qid"]][a]["em"] for a in ARMS) for ep in episodes) / n
    oracle_rr = sum(max(by_q[ep["qid"]]["reconsider"]["em"], by_q[ep["qid"]]["retrieve"]["em"]) for ep in episodes) / n

    init = em["retain"]
    recovery_harm = {}
    for a in ("fresh", "reconsider", "retrieve"):
        wrong = [i for i, c in enumerate(init) if c == 0]
        right = [i for i, c in enumerate(init) if c == 1]
        recovery_harm[a] = {
            "recovered": sum(em[a][i] for i in wrong),
            "initially_wrong": len(wrong),
            "harmed": sum(1 - em[a][i] for i in right),
            "initially_right": len(right),
        }

    # retrieve vs reconsider discordance
    rr = Counter((em["reconsider"][i], em["retrieve"][i]) for i in range(n))

    # answer-change rates (string level), independent of correctness
    changed = {
        a: sum(
            ep["interventions"][a]["answer"].strip().lower() != ep["initial"]["answer"].strip().lower()
            for ep in episodes
        )
        for a in ("fresh", "reconsider", "retrieve")
    }

    # ---- sufficiency
    suf = [ep["sufficiency"]["score"] for ep in episodes]
    suf_counts = Counter(suf)
    labels = Counter(ep["sufficiency"]["label"] for ep in episodes)
    em_by_suf = {}
    for s in sorted(k for k in suf_counts if k is not None):
        idx = [i for i, v in enumerate(suf) if v == s]
        em_by_suf[s] = {
            "n": len(idx),
            "initial_em": sum(init[i] for i in idx) / len(idx),
            "reconsider_em": sum(em["reconsider"][i] for i in idx) / len(idx),
            "retrieve_em": sum(em["retrieve"][i] for i in idx) / len(idx),
        }

    # ---- confidence
    conf = [ep["initial"]["confidence"] for ep in episodes]
    conf_valid = [c for c in conf if c is not None]
    brier = (
        sum((c / 100 - y) ** 2 for c, y in zip(conf, init) if c is not None) / len(conf_valid)
        if conf_valid
        else None
    )

    # ---- retrieval audit
    ra = [by_q[ep["qid"]]["retrieval_audit"] for ep in episodes]
    adds_gold = sum(r["additional_adds_gold"] for r in ra)
    audit = {
        "initial_paragraph_recall_mean": statistics.mean(r["initial"]["paragraph_recall"] for r in ra),
        "initial_sentence_recall_mean": statistics.mean(r["initial"]["sentence_recall"] for r in ra),
        "after_paragraph_recall_mean": statistics.mean(r["after_additional"]["paragraph_recall"] for r in ra),
        "after_sentence_recall_mean": statistics.mean(r["after_additional"]["sentence_recall"] for r in ra),
        "initial_full_paragraph_recall": sum(r["initial"]["paragraph_recall"] == 1 for r in ra),
        "after_full_paragraph_recall": sum(r["after_additional"]["paragraph_recall"] == 1 for r in ra),
        "additional_adds_gold": adds_gold,
        "additional_only_distractors": sum(r["additional_all_distractors"] for r in ra),
    }

    # ---- cost
    cost = {}
    for s in STEPS:
        recs = [calls[(ep["qid"], s)]["meta"] for ep in episodes]
        cost[s] = {
            "prompt_tokens_mean": statistics.mean(m["prompt_tokens"] or 0 for m in recs),
            "gen_tokens_mean": statistics.mean(m["gen_tokens"] or 0 for m in recs),
            "gen_tokens_max": max(m["gen_tokens"] or 0 for m in recs),
            "wall_s_mean": statistics.mean(m["wall_s"] for m in recs),
            "wall_s_max": max(m["wall_s"] for m in recs),
        }
    per_q_wall = [sum(calls[(ep["qid"], s)]["meta"]["wall_s"] for s in STEPS) for ep in episodes]
    # exclude the first question (model load) from the throughput estimate
    steady = per_q_wall[1:] if len(per_q_wall) > 1 else per_q_wall
    proj_h = statistics.mean(steady) * REMAINING_QUESTIONS / 3600

    # ---- repeat check (optional)
    repeat = None
    rp = out / "repeat_initial.jsonl"
    if rp.exists():
        rows = read_jsonl(rp)
        from ample.evaluation import exact_match_score

        same_ans = sum(r["answer_same"] for r in rows)
        em_changed = sum(
            exact_match_score(r["answer_repeat"], gold[r["qid"]].answer)
            != exact_match_score(r["answer_original"], gold[r["qid"]].answer)
            for r in rows
        )
        repeat = {"n": len(rows), "same_answer": same_ans, "em_changed": em_changed}

    gate = {
        "G1_valid_outputs": (statuses.get("ok", 0), n_calls, statuses.get("ok", 0) >= 0.95 * n_calls),
        "G2_length_stops": (statuses.get("length", 0), statuses.get("length", 0) <= 2),
        "G3_sufficiency_variation": (
            dict(suf_counts),
            len([k for k in suf_counts if k is not None]) >= 3 and max(suf_counts.values()) <= 0.8 * n,
        ),
        "G4_retrieval_adds_gold": (adds_gold, adds_gold >= 0.2 * n),
        "G5_rr_discordance": (rr[(0, 1)] + rr[(1, 0)], rr[(0, 1)] + rr[(1, 0)] >= 0.1 * n),
        "G6_oracle_headroom_pp": (round(100 * (oracle - best_fixed), 1), oracle - best_fixed >= 0.05),
        "G7_initial_em": (round(acc["retain"], 3), 0.20 <= acc["retain"] <= 0.85),
        "G8_projected_hours_remaining": (round(proj_h, 2), proj_h <= 24),
        "G9_infra_exhausted": (infra_exhausted, infra_exhausted == 0),
    }

    report = {
        "n_questions": n,
        "status_counts": dict(statuses),
        "calls_with_retries": retried,
        "accuracy_em": acc,
        "accuracy_f1": {a: sum(v) / n for a, v in f1.items()},
        "oracle_em_all_arms": oracle,
        "oracle_em_reconsider_or_retrieve": oracle_rr,
        "best_fixed_em": best_fixed,
        "recovery_harm": recovery_harm,
        "reconsider_vs_retrieve_em_table": {f"rc={k[0]},rt={k[1]}": v for k, v in sorted(rr.items())},
        "answer_changed_vs_initial": changed,
        "sufficiency_counts": {str(k): v for k, v in sorted(suf_counts.items(), key=lambda x: (x[0] is None, x[0]))},
        "sufficiency_labels": dict(labels),
        "em_by_sufficiency": em_by_suf,
        "confidence_counts": dict(Counter(conf)),
        "brier_initial": brier,
        "retrieval_audit": audit,
        "cost": cost,
        "per_question_wall_s_mean_excl_first": statistics.mean(steady),
        "repeat_check": repeat,
        "gate": gate,
        "gate_pass": all(v[-1] for v in gate.values()),
    }
    (out / "feasibility.json").write_text(json.dumps(report, indent=2, sort_keys=True) + "\n")

    # per-question table for human review (gold shown: this is pilot data)
    rows = []
    for ep in episodes:
        s = by_q[ep["qid"]]
        rows.append(
            {
                "qid": ep["qid"],
                "qtype": s["qtype"],
                "gold": gold[ep["qid"]].answer,
                "initial": ep["initial"]["answer"],
                "conf": ep["initial"]["confidence"],
                "suf": ep["sufficiency"]["score"],
                "fresh": ep["interventions"]["fresh"]["answer"],
                "reconsider": ep["interventions"]["reconsider"]["answer"],
                "retrieve": ep["interventions"]["retrieve"]["answer"],
                "em": {a: s[a]["em"] for a in ARMS},
                "init_para_recall": s["retrieval_audit"]["initial"]["paragraph_recall"],
                "after_para_recall": s["retrieval_audit"]["after_additional"]["paragraph_recall"],
            }
        )
    with (out / "pilot_cases.jsonl").open("w") as f:
        for r in rows:
            f.write(json.dumps(r, ensure_ascii=False) + "\n")
    print(json.dumps(report, indent=2, sort_keys=True))


if __name__ == "__main__":
    main()
