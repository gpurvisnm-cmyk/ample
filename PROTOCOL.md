# Protocol: evidence sufficiency for post-answer intervention selection

**Version 0.2 (inference configuration frozen 2026-11-25; policies and analysis not yet frozen).** Changes after the freeze are recorded in
the Amendments section, with timing relative to access to held-out outcomes.
This is a committed prospective protocol, not an externally registered study.

Items marked **[DECIDE]** need the PI's approval before the Milestone 3 freeze.

---

## 1. Question

In bounded-candidate multi-hop QA, does an evidence-sufficiency assessment of
the initial context identify **which** corrective intervention improves a
model's answer, beyond predicting **whether** the initial answer is wrong?

* **H1, predictive (sanity check).** Lower sufficiency is associated with
  lower initial-answer EM.
* **H2, differential (mechanism).** T_i = EM(retrieve) − EM(reconsider) is
  larger when sufficiency is low than when it is high.
* **H3, decision policy (primary, revised by A4).** On held-out questions,
  with a retrieval budget of 50% of questions (the rest keep their initial
  answer), allocating retrieval with confidence + sufficiency yields higher EM
  than allocating it with confidence alone.
  *(Original H3 was the 100% forced choice between retrieve and reconsider.
  It is retained as a secondary analysis.)*

## 2. Setting

* **Data:** HotpotQA distractor, official validation file (7,405 questions;
  CC BY-SA 4.0). Our "eval" split is an **internally held-out partition of the
  validation set**, not the official test set.
* **Splits:** pilot 20 / dev 40 / eval 200. Ids are sampled from one shuffled
  list (seed 20261125) and frozen in `data/frozen/splits.json`. Near-duplicates
  are excluded by question-token Jaccard ≥ 0.8; none were found. See
  `data/frozen/split_audit.json` for the type mix and title overlap (dev~eval
  share 4 candidate titles; no other overlap).
* **Setting label:** bounded-candidate retrieval. Each question has ten
  candidate paragraphs, which always include the two gold paragraphs. This is
  not open-domain retrieval.

## 3. Leakage controls

* The inference view (`QuestionInput`: id, question, candidates) and the gold
  view (`GoldRecord`: answer, type, level, supporting facts) live in separate
  modules and files. Inference modules never import the gold module (enforced
  by AST tests in `tests/test_leakage.py`).
* The eval gold file is **not written to disk** until the protocol is frozen
  (`data/frozen/PROTOCOL_FROZEN` marker; tested).
* Supporting-fact annotations are used only for the retrospective retrieval
  audit, never for routing.

## 4. Retrieval

Okapi BM25 (k1 = 1.5, b = 0.75, stopwords removed, lowercase alphanumeric
tokens). IDF comes from all 66,581 distinct candidate paragraphs in the
validation file; this background collection contains no labels. The query is
the original question. Ties go to the earlier candidate index. Duplicate titles
are dropped.

* **Initial evidence:** top 2 distinct paragraphs.
* **Additional evidence:** ranks 3–4, appended after the initial passages with
  their labels unchanged (P3, P4). The original evidence is preserved.
* **Additional evidence after A1:** link-following. Remaining candidates
  whose title is mentioned in the initial passages come first, then the rest,
  each in BM25 order.
* Paragraphs are capped at 300 words. The cap was never hit in the pilot.

## 5. Model and decoding

| Item | Value |
|---|---|
| Model | `qwen3.5:9b`, digest `d63f830f28d5`, 9.65B params, **NVFP4** quantization, MLX runner |
| Runtime | Ollama server 0.40.18 (client CLI 0.31.1; unused, we call the HTTP API) |
| Hardware | Apple M3, 8 cores, 16 GB unified memory, macOS 27.0 |
| Context | `num_ctx` 8192. Model maximum 262,144. Largest pilot prompt ≈ 1.2k tokens |
| Thinking | **off** (`think: false`) (A3, PI) |
| Output | JSON-schema-constrained (`format`), validated again by our parser |
| Answer calls (initial, fresh, reconsider, retrieve) | T = 0.7, top_p 0.8, top_k 20, min_p 0, presence_penalty 0, repeat_penalty 1, `num_predict` 128 (A3, PI) |
| Sufficiency call | T = 0 (greedy), `num_predict` 256 |
| Seeds | sha256(base, qid, tag). Initial and sufficiency each get their own seed. The three interventions share one seed per question (common random numbers) |

**Reproducibility caveat (measured):** identical requests with the same seed
are **not** reproducible on this runtime, even greedy. Repeated calls can give
different answers. The raw outputs are therefore the experimental record;
analysis is reproducible from them, inference is not. Pilot nondeterminism is
quantified in `results/pilot/feasibility.json` (`repeat_check`).

## 6. Calls per question

1. **Initial answer** (question + initial passages) → answer, confidence 0–100.
2. **Sufficiency** (question + initial passages; *no answer*) → missing
   information, explanation, score 0–4, label.
3. Three interventions, executed in a per-question rotated order (all six
   permutations occur). Each is built from the initial state only:
   * **Fresh:** prompt byte-identical to the initial prompt, different seed.
   * **Reconsider:** initial passages + initial answer + "check and correct" instruction.
   * **Retrieve:** the *same template as reconsider*, with passages P1–P4
     instead of P1–P2. This is the only difference, which a test enforces.
4. **Retain** needs no call.

All active arms get one generation call with the same output schema and
`num_predict`. Retrieve has a longer input (about +330 prompt tokens in the
pilot), so equal call counts are **not** equal compute. Prompt and generated
tokens and wall time are logged per call.

### Sufficiency rubric (proposed; to be checked against PI annotations)
0 no useful evidence · 1 some relevant information, major information missing ·
2 substantial evidence, at least one needed fact/inference unsupported ·
3 sufficient with reasonable inference · 4 directly and completely supports the answer.
The prompt asks for the missing information first (after Jain & Garimella 2025).
This rubric is our own. It is not the Sufficient Context autorater, and it is
not an established metric.

### Cheap baselines (no model call)
BM25 rank margin (score of rank 2 minus rank 3) and question-term coverage of
the initial passages.

## 7. Invalid outputs

Statuses: `ok`, `parse_error`, `invalid_value`, `empty`, `length`, `infra_error`.

* Only `infra_error` (connection, HTTP, timeout) is retried: at most 3
  attempts per call, with every attempt logged. A call that still fails is
  re-attempted on resume.
* Parse, empty, and length failures are final and are never retried.
* Invalid **initial** answer: answer = "" (scored wrong), confidence missing.
* Invalid **intervention**: falls back to the initial answer, and the fallback
  is flagged and counted.
* Invalid **sufficiency**: score missing. The policy falls back to the
  confidence-only rule's decision.
* Missing **confidence**: treated as the lowest confidence.
* No record is excluded from the primary analysis. Analyses that exclude
  records are labelled sensitivity analyses.

## 8. Scoring

Official HotpotQA `normalize_answer` / EM / F1, ported verbatim and unit
tested. EM is primary and F1 secondary. A blinded manual audit covers EM≠F1
disagreements on dev (sample of ≤ 30). The evaluator is never swapped
after outcomes are seen.

## 9. Policies (fit on dev only) (secondary since A4)

Unit of analysis: the question. Every arm is observed for every question, so
policies are evaluated retrospectively with no further inference.

**Fixed:** always retain / fresh / reconsider / retrieve.

**Primary forced choice (100% allowance, retrieve vs reconsider):**

* *Confidence-only:* retrieve if conf < τ_c, otherwise reconsider.
  τ_c ∈ {50, 60, 70, 80, 90, 95, 100}, both directions allowed (14 rules).
* *Sufficiency-only:* retrieve if score ≤ τ_s, otherwise reconsider.
  τ_s ∈ {0, 1, 2, 3}, both directions (8 rules).
* *Combined:* retrieve if (score ≤ τ_s) ∘ (conf < τ_c), with ∘ ∈ {OR, AND}
  (56 rules).
* *Fitting:* maximize dev EM. Ties are broken by dev F1, then the a-priori
  direction (low sufficiency / low confidence → retrieve), then the smaller
  threshold.
* *Flexibility caveat:* the combined family has more rules than
  confidence-only, which favours it on dev. Held-out evaluation is the guard.
  We also report sufficiency-only, which has fewer rules than confidence-only.

**Budget-aware (secondary):** at allowances of 25/50/75/100% of questions,
intervene on the lowest-confidence questions (tie-break defined at freeze) and
retain the rest. For selected questions, the forced-choice rule picks the arm.
Report marginal benefit (diagnostic already available) and end-to-end benefit
(charging the sufficiency call's tokens).

**Hindsight oracle:** the best observed arm per question. Labelled as
non-deployable routing headroom.

### 9a. Budget allocation policies (primary since A4)

Each policy gives every question a priority. The top ⌈0.5·n⌉ questions
receive the retrieve intervention and the rest retain their initial answer.
Both policies spend exactly the same number of retrieval calls.

* *Confidence-only:* the priority is low confidence. The PI chooses the
  family on dev from a predetermined set fixed before fitting, e.g.
  verbalized confidence ascending with ties broken by answer log-prob
  ascending, log-prob alone, or their rank average. Log-prob is free, so
  using it strengthens this baseline.
* *Combined:* confidence plus sufficiency. The PI fixes a small family
  before fitting, e.g. sufficiency-then-confidence lexicographic, or a rank
  average with weight w ∈ {0.25, 0.5, 0.75}.
* Remaining ties are broken by sha256(qid), which is uninformative.
* Fitting maximizes dev EM at the 50% budget. The two families must be of
  comparable size, with the number of candidate rules reported.
* Missing sufficiency: that question gets the confidence-only priority
  component. Missing confidence: lowest confidence.

## 10. Endpoints

* **Primary (A4):** held-out EM(combined allocation) − EM(confidence-only
  allocation) at the 50% retrieval budget, in percentage points. Paired
  analysis per §11. Both arms use the same retrieve outputs. The two
  policies can differ only on questions one selects and the other does not.
* **Secondary, former primary:** the 100% forced choice between retrieve and
  reconsider (§9 rules).
* **Secondary:** budgets of 25% and 75%. End-to-end cost: the combined policy
  pays one sufficiency call per question (pilot mean ≈ 574 prompt + 79
  generated tokens, ≈ 19 s). This is reported next to its accuracy.
* **Secondary:** F1; gain over retain; gain over the best fixed arm chosen on
  dev; recovery = (initially wrong → right) / initially wrong; harm =
  (initially right → wrong) / initially right; net gain; tokens and latency per
  question; diagnostic overhead; accuracy per budget; accuracy vs tokens;
  invalid-output rates.
* **Mechanism (H2):** mean T_i within sufficiency groups (thresholds fixed on
  dev) and the contrast between groups.
* **Predictive vs prescriptive:** AUROC (or rank correlation) of sufficiency
  for initial EM, versus for 1[T_i > 0] among discordant questions.
* **Calibration:** reliability diagram and Brier score of initial confidence.

## 11. Statistics

* D_i = EM_i(combined) − EM_i(confidence-only). Report the mean, a paired
  bootstrap 95% CI (resampling questions; B = 10,000; seed recorded), the
  discordant counts (b, c), an exact McNemar test, and n.
* Group-wise T_i: bootstrap CIs per group and for the contrast.
* Intervals are conditional on the sampled questions, the dev-fitted policies,
  and this model and configuration. They do not cover sampling nondeterminism
  or policy-fitting variance.
* **Minimum practically meaningful improvement:** 5 pp (A3, PI).
* **Power (simulated, exact McNemar, α = 0.05, n = 200):** 5 pp is detected
  with probability ≈ 0.55 when 10% of questions are discordant, and ≈ 0.29 at
  20% discordance. 8 pp: ≈ 0.96 and 0.68 respectively. The study is therefore
  **underpowered for a 5 pp effect** unless discordance is low. A
  non-significant result will be reported as inconclusive, not as evidence of
  no effect. Sample size will not be increased after looking at results.
* One primary endpoint. Everything else is secondary or exploratory, and no
  subgroup search happens after held-out outcomes are seen.

## 12. Human validation

The PI rates sufficiency (same 0–4 rubric) for 30 pilot+dev items, seeing only
the question and initial passages (no model outputs, no gold). Agreement is
reported as quadratic-weighted κ and a confusion matrix, as descriptive
statistics only: a single annotator is not ground truth.

## 13. Sequence

Pilot → feasibility report → **PI go/no-go** → dev run → PI annotations →
fit policies → freeze (commit hash + `PROTOCOL_FROZEN`) → materialize eval
gold only after eval inference and policy configuration are committed → eval
run → frozen analysis.

## Amendments

**A1 (2026-11-25, after the pilot, before any dev/eval inference; pilot gold
seen, dev/eval gold not).** The pilot failed gate G4: question-BM25 ranks 3–4
added an annotated supporting paragraph for only 3/20 questions. Diagnosis:
for 13/20 questions the initial top-2 missed a gold paragraph, and that
paragraph was usually the second-hop *bridge* paragraph, ranked last (10th of
10) in 7/13 cases. The HotpotQA distractors were themselves retrieved by
question similarity, so ranking by the question systematically prefers
distractors over a bridge entity the question never names.
*Correction (the one bounded correction allowed by the gate):* additional
evidence now puts first the remaining candidates whose title (or title
without a trailing parenthetical) is mentioned in the initial passages, in BM25
order, then the rest in BM25 order. This needs no model call and no gold, and
the original question still determines the initial ranking. Pilot effect on
retrieval alone: gold added 3 → 10/20; full paragraph recall after retrieval
10 → 16/20.
*Caveat:* the correction was chosen after inspecting pilot supporting facts,
so pilot retrieval numbers are optimistic. Dev and eval are untouched by this
choice. The primary experiment no longer uses "original-question BM25 ranks
3–4" for retrieval. Link-following is a deterministic stand-in for following
the evidence's entity links, and it is reported as such.

**A2 (2026-11-25, PI decision, same timing).** Every answer call also requests
token log-probabilities. `answer_logprob` = the sum of log-probs over tokens
overlapping the answer string. Rule, fixed now: if verbalized confidence puts
> 80% of pilot initial answers at a single value, log-prob confidence becomes
the primary confidence signal. Otherwise verbalized stays primary and log-prob
is secondary. Pilot: 14/20 (70%) at 100, so **verbalized remains primary**.
Log-probs are not available for pilot calls made before A2.

**A4 (2026-11-25, PI decision, after the corrected pilot; before any dev or
eval inference; dev/eval gold not accessed).** The corrected pilot still failed
G6: "always retrieve" equalled the hindsight oracle (70% EM; retrieve never
harmed and was never beaten, n = 20). The 100% forced-choice primary endpoint
therefore has little headroom. Pilot budget analysis showed headroom when
retrieval is rationed (at 50%: oracle 70%, random allocation 57.5%). The
primary endpoint becomes budget-constrained allocation (H3 revised, §9a,
§10). This was the brief's pre-specified budget-aware analysis, now promoted.
No arms, calls, data, or model settings change.
*Disclosure:* pilot outcomes, including the illustrative observation that
lowest-sufficiency-first allocation looked better than lowest-confidence-first,
were seen before this choice. The pilot is excluded from all confirmatory
analyses. Re-assessed under A4, G6′ (oracle minus random allocation at the 50%
budget ≥ 5 pp) passes at 12.5 pp, but G6′ was defined after the data and is
reported as such.

**A3 (2026-11-25, PI decisions).** Thinking off. T = 0.7 for all answer calls,
greedy for sufficiency. Minimum meaningful effect 5 pp.

**A5 (2026-11-26, after dev/eval inference; before any dev outcome was
scored; eval gold not materialized).**
* *Annotation:* the planned blind human rating (§12) was not carried out.
  In its place, a second language model rated the 30 packet items blind to
  model outputs and gold, from the packet text only
  (`annotation/sufficiency_annotations_lm.csv`). §12 is therefore re-labelled
  "second-model agreement": κ between two language models, not validation
  against a human. The second rater is not independent of the study design.
  `annotation/sufficiency_annotations.csv` (human) stays empty.
* *Allocation families (§9a), fixed before scoring dev, 4 rules each:*
  confidence-only = {verbalized then log-prob (lex); rank average of
  verbalized and log-prob with w_verbalized ∈ {0.5, 1, 0}}; combined =
  {sufficiency then confidence-lex (lex); rank average of sufficiency and
  confidence-lex with w_suff ∈ {0.5, 0.75, 0.25}}. Ranks are taken within the
  evaluated split. Ties in fitting: dev F1, then the listed order.
* *H2 groups, fixed now:* sufficiency {0–1}, {2–3}, {4}.
* *Forced choice (§9):* sufficiency and combined rules defer to the fitted
  confidence-only rule when sufficiency is missing.
