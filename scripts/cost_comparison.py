"""Post hoc: accuracy and estimated inference cost of each deployable policy.

    python scripts/cost_comparison.py

Not prospectively specified. Writes results/evaluation/cost_comparison.json.
Cost per question is the mean over questions of the calls the policy makes:
  retain             initial
  always retrieve    initial + retrieve
  confidence @ b     initial + retrieve for the selected share
  combined @ b       initial + sufficiency + retrieve for the selected share
Wall time is from this machine (Apple M3, 16 GB) and is an estimate only.
"""

from __future__ import annotations

import json
import sys
from pathlib import Path

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT / "src"))

from ample.data import read_jsonl  # noqa: E402
from ample.evaluation import score_episode  # noqa: E402
from ample.gold import gold_from_json  # noqa: E402
from ample.policies import AllocationRule, signals_of  # noqa: E402
from ample.stats import compare_paired  # noqa: E402

KEYS = ("prompt_tokens", "gen_tokens", "wall_s")
REPS, SEED = 10_000, 20261126


def main() -> None:
    eps = read_jsonl(ROOT / "results/evaluation/episodes.jsonl")
    gold = {g["qid"]: gold_from_json(g) for g in read_jsonl(ROOT / "data/work/gold/eval.jsonl")}
    pol = json.loads((ROOT / "results/development/policies.json").read_text())
    sc = {ep["qid"]: score_episode(ep, gold[ep["qid"]]) for ep in eps}
    qids = [ep["qid"] for ep in eps]
    sig = [signals_of(ep) for ep in eps]
    n = len(eps)

    def cost(ep, steps):
        return {k: sum(ep["cost"][s][k] or 0 for s in steps) for k in KEYS}

    def policy(name, selected: set[str], with_sufficiency: bool):
        em, tot = [], {k: 0.0 for k in KEYS}
        for ep in eps:
            q = ep["qid"]
            steps = ["initial"] + (["sufficiency"] if with_sufficiency else []) + (["retrieve"] if q in selected else [])
            em.append(sc[q]["retrieve" if q in selected else "retain"]["em"])
            for k, v in cost(ep, steps).items():
                tot[k] += v
        return name, em, {k: v / n for k, v in tot.items()}

    conf = AllocationRule(**pol["allocation"]["confidence"]["chosen"])
    comb = AllocationRule(**pol["allocation"]["combined"]["chosen"])
    rows = [
        policy("retain", set(), False),
        policy("always retrieve", set(qids), False),
        policy("confidence-only @50%", conf.select(qids, sig, 0.5), False),
        policy("combined @50%", comb.select(qids, sig, 0.5), True),
        policy("combined @100%", set(qids), True),
    ]
    for b in (0.25, 0.75):
        rows.append(policy(f"confidence-only @{int(b * 100)}%", conf.select(qids, sig, b), False))
        rows.append(policy(f"combined @{int(b * 100)}%", comb.select(qids, sig, b), True))
    em = {name: e for name, e, _ in rows}
    out = {
        "note": "Post hoc, not prospectively specified. Wall time measured on an Apple M3 (16 GB); estimate only.",
        "n": n,
        "policies": {name: {"em": sum(e) / n, **{f"mean_{k}": round(c[k], 3) for k in KEYS}} for name, e, c in rows},
        "always_retrieve_minus_combined_50": {
            k: v for k, v in compare_paired(em["always retrieve"], em["combined @50%"], reps=REPS, seed=SEED).__dict__.items()
        },
    }
    path = ROOT / "results/evaluation/cost_comparison.json"
    path.write_text(json.dumps(out, indent=2) + "\n")
    print(json.dumps(out, indent=2))


if __name__ == "__main__":
    main()
