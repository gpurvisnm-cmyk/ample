# Feasibility report (Milestone 2)

**Recommendation: no-go for the protocol as written. Go, subject to one
decision, for a budget-allocation primary endpoint (Option A below).**

The harness is reliable and fast enough. The blocker is scientific, not
infrastructural. Once retrieval brings in the missing evidence, "always
retrieve" was never worse than any other arm on any pilot question. The
pre-committed primary comparison (a 100%-allowance forced choice between
retrieve and reconsider) therefore had zero routing headroom on the pilot.

Gate thresholds: `docs/feasibility_gate.md` (committed before the pilot).
Raw records: `results/pilot/` (original design) and `results/pilot_a1/`
(after correction A1). Numbers below regenerate with
`python scripts/feasibility.py results/pilot_a1 pilot`.

## Gate results

| Gate | Pilot (original) | Pilot after A1 | Threshold |
|---|---|---|---|
| G1 valid outputs | 100/100 | 100/100 | ≥ 95 ✅ |
| G2 length stops | 0 | 0 | ≤ 2 ✅ |
| G3 sufficiency spread | {0:1, 1:10, 2:2, 4:7} | same | ≥ 3 values, none > 80% ✅ |
| G4 retrieval adds gold | **3/20** ❌ | 10/20 ✅ | ≥ 4 |
| G5 retrieve ≠ reconsider (EM) | **1/20** ❌ | 4/20 ✅ | ≥ 2 |
| G6 oracle − best fixed | **0 pp** ❌ | **0 pp** ❌ | ≥ 5 pp |
| G7 initial EM | 45% | 45% | 20–85% ✅ |
| G8 projected hours, 240 q | 3.5 h | 3.6 h | ≤ 24 ✅ |
| G9 infra failures | 0 | 0 | 0 ✅ |

The corrected design still fails G6. Under the brief's rule, the study stopped
here and did not run dev or eval.

## What happened

**Retrieval (cause of G4, fixed by A1).** In 13/20 questions the initial BM25
top-2 missed a gold paragraph. The missing one was almost always the
*bridge* paragraph, which the question never names, ranked last (10/10) in
7 of 13. HotpotQA's distractors were themselves retrieved by question
similarity, so question-BM25 is close to adversarial for the second hop. A1
follows entity mentions from the initial passages first (no model call, no
gold). Effect: gold added 3 → 10/20, full gold recall after retrieval
10 → 16/20. Caveat: A1 was chosen after seeing pilot supporting facts.

**Outcomes after A1 (EM, n = 20):**

| Arm | EM | F1 | Recovered / 11 wrong | Harmed / 9 right | Answers changed |
|---|---|---|---|---|---|
| Retain | 45% | 0.49 | – | – | – |
| Fresh | 45% | 0.54 | 0 | 0 | 5 |
| Reconsider | 50% | 0.56 | 1 | 0 | 3 |
| Retrieve | **70%** | 0.77 | 5 | 0 | 7 |
| Hindsight oracle | 70% | | | | |

Retrieve weakly dominated every arm on every question. Its evidence is a
superset of reconsider's, and it caused no harm here. **0/9 harm is
compatible with a true harm rate up to ~34%** (95% exact upper bound), so
this is not proof of dominance. It does mean the forced-choice endpoint is
likely to have little headroom at n = 200.

**Sufficiency looks prescriptive, not only predictive (n = 20, unfitted, illustrative only).**

| Sufficiency score | n | Initial EM | Reconsider EM | Retrieve EM |
|---|---|---|---|---|
| 0 | 1 | 0% | 0% | 0% |
| 1 | 10 | 20% | 30% | **70%** |
| 2 | 2 | 50% | 50% | 50% |
| 4 | 7 | 86% | 86% | 86% |

All 5 retrieval gains had sufficiency = 1. Their confidences were 100, 95,
100, 100, and 50. This is the H2 pattern: retrieval helps where the
evidence looked insufficient, and confidence did not flag those cases.

**Budget headroom exists** (choose which questions get retrieval; the rest
keep their initial answer):

| Retrieval budget | Oracle | Random (expected) | Lowest confidence first | Lowest sufficiency first |
|---|---|---|---|---|
| 25% (5 q) | 70% | 51% | 50% | 60% |
| 50% (10 q) | 70% | 58% | 60% | 65% |
| 75% (15 q) | 70% | 64% | 65% | 70% |

**Sufficiency scorer.** Two of 13 missing-gold questions were rated 4
("complete"), so it errs on the lenient side sometimes. Its explanations
occasionally contradict its own missing-information field. The blind
annotations were meant to test this.

**Confidence.** 14/20 initial answers had confidence 100 (Brier 0.41).
That is below the pre-declared 80% degeneracy threshold, so verbalized
confidence stays primary (A2). Log-probs will be logged from dev onward.

**Nondeterminism.** Re-sending the 20 identical initial requests (same
seed) changed 4/20 answers and 1/20 EM outcomes. Only 9/20 raw outputs were
byte-identical. The same noise sits inside every intervention, and the fresh
arm measures it (5 answers changed, 0 EM changes).

**Cost (means per call, after A1).** Prompt tokens: initial 443,
reconsider 510, retrieve 788, sufficiency 574. Generated tokens ≈ 18 per
answer call and 79 per sufficiency call. Sufficiency is the most expensive
call (19 s mean, versus 7–14 s). Per question ≈ 52 s with all 5 calls.
Throughput was lower than in the first probe while about 5 GB of swap was in
use. Another large app was open alongside the model.

## Options

**A. (Recommended) Make budget-constrained allocation the primary endpoint.**
This is the brief's own "budget-aware" analysis, promoted. Primary: at a
50% retrieval budget, held-out EM when questions are ranked for retrieval
by confidence + sufficiency, versus confidence alone (the rest retain). It
stays within the research question: deciding *which* questions receive the
evidence intervention. H2 (retrieve − reconsider by sufficiency) and the
forced-choice comparison become secondary. Reconsider and fresh stay as
controls. No new arms, no extra calls, and a same-sized run (~3.6 h).
Requires amendment A4 before dev.

**B. Keep the protocol as written.** Run it and expect the primary
endpoint to be near zero because "always retrieve" is close to optimal.
That is a legitimate but low-information result.

**C. Stop here.** Write up the pilot as a feasibility finding.

Under A, everything else stays as committed: one primary comparison,
policies fit on dev only, and eval gold sealed until the freeze.
