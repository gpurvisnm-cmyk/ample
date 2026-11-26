# Feasibility gate (fixed before the pilot run)

Committed before any pilot model output was scored. The pilot is 20 questions
(`data/frozen/splits.json`, split `pilot`), 5 model calls each = 100 calls.

The gate decides whether the full study is worth running. It does **not** require
the sufficiency-guided policy to beat any baseline.

| # | Criterion | Threshold | Why |
|---|-----------|-----------|-----|
| G1 | Structurally valid outputs (status `ok`) across all 100 calls | ≥ 95 | Tacit lesson: do not start without reliable outputs |
| G2 | Calls stopped at the token limit (`done_reason == "length"`) | ≤ 2 | Output budget is sufficient |
| G3 | Sufficiency score variation | ≥ 3 distinct scores used, and no single score on > 80% of questions | A routing signal needs spread |
| G4 | Additional retrieval adds ≥ 1 annotated supporting paragraph | ≥ 4 of 20 questions (20%) | Retrieve arm must be able to help |
| G5 | Retrieve vs. reconsider disagree in EM correctness | ≥ 2 of 20 questions (10%) | Something to route on |
| G6 | Hindsight-oracle EM over {retain, fresh, reconsider, retrieve} minus best single fixed arm | ≥ 5 pp | Routing headroom |
| G7 | Initial EM | between 20% and 85% | Avoid floor/ceiling |
| G8 | Projected wall-clock for the remaining 240 questions (dev + eval), from measured pilot throughput | ≤ 24 h | Hardware/time budget |
| G9 | No infrastructure failures that exhaust retries; no memory pressure warnings during the run | 0 | Harness reliability |

Also measured, without a pass/fail threshold, so later analyses can be interpreted:

* Run-to-run nondeterminism: the 20 initial-answer requests are re-sent once with
  identical bodies (same seed) after the pilot. Report the fraction whose
  parsed answer changes and whose EM changes. (Smoke testing showed identical
  requests are not reproducible on this runtime.)
* Self-reported confidence distribution (a degenerate distribution, e.g. almost
  always 100, would cripple the confidence-only baseline).
* Prompt/generated tokens and latency per call type.

**If the gate fails:** diagnose the cause, propose one bounded correction, rerun
the pilot once. If the corrected design still fails, stop.
