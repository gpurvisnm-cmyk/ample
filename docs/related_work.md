# Related work and novelty assessment

Status: Milestone 1. The **Read** column says how each
paper was examined. "Full text" means the paper body was read, though a long
appendix may have been only partly covered. Numbers marked † came from
partially read sections and must be checked against the paper before they go
into the report.

## Matrix

| Work | Research question | Decision signal | Interventions / actions | Before or after an initial answer? | Controls | Metrics | Relation to this project | Read |
|---|---|---|---|---|---|---|---|---|
| **Sufficient Context** (Joren et al., ICLR 2025; arXiv 2411.06037) | Is the retrieved context sufficient, and how do models behave when it is or is not? | Binary sufficiency autorater (Gemini 1.5 Pro 1-shot; FLAMe for open models) over (question, context), **no answer shown**; self-rated P(True)/P(Correct) | Answer vs **abstain** (selective generation); fine-tuning to abstain | After: the abstain decision uses the model's answer confidence | Autorater validated on 115 human-labelled instances (acc 0.93, F1 0.935) | Coverage–accuracy curves; correct / abstain / hallucinate rates stratified by sufficiency | **Closest prior work.** Gives the definition we adapt (sufficiency = a plausible answer can be derived from the context, ground truth not required, multi-hop needs every hop). Shows that sufficiency adds to confidence when predicting *error* (our H1 analogue). It does **not** test retrieval or any corrective action. Its limitations section names "retrieve more or answer" as unexplored. HotpotQA is open-domain here (wiki-18, e5, top-5), not distractor. | Full text (v3 HTML); appendix prompt only partly |
| **S2G-RAG** (Li et al., ACL 2026) | In iterative multi-hop RAG, when should retrieval stop, and what should it fetch next? | Distilled judge (Llama-3.2-3B, LoRA) predicts binary sufficiency + structured gap items from (q, evidence); answer not shown | Stop and answer vs continue retrieving (gap-guided query) | **Before** answering: the reasoner runs only after the judge says sufficient or the budget runs out | Baselines IR-CoT, SIM-RAG, Self-RAG, FLARE, RAG-Critic; BM25 and E5 | EM/F1 on TriviaQA, HotpotQA (open corpus), 2Wiki | Uses sufficiency to drive **retrieval**, which is closer to our intervention question. It has no reconsider-with-same-evidence arm, no confidence-only comparison, and no per-question paired outcomes. Its question is pipeline accuracy, not whether the diagnostic is prescriptive. | Full text via PDF extraction (method, setup, main table) |
| **Knowing What's Missing** (Jain & Garimella, arXiv 2512.06476) | Can naming the missing information make sufficiency judgments more reliable? | Identify-then-verify: sample gap hypotheses, take a consensus, verify with GPT-4o; binary | None (classification only). Gap lists are called "actionable" but not tested | N/A | Compared against the Sufficient-Context autorater and MIGRES; McNemar tests | Sufficiency classification accuracy (HotpotQA distractor, with negatives made by removing gold paragraphs) | Motivates our "name the missing information first" field in the sufficiency prompt. It does not test interventions. | Full text (v3 HTML) |
| **Adaptive-RAG** (Jeong et al., NAACL 2024) | Pick no / single-step / multi-step retrieval per query to trade accuracy against cost | T5 classifier predicts query complexity from the **question alone** | No retrieval, single-step, iterative multi-step (IRCoT) | **Before** any answer | Reports time per query and retrieval steps; oracle-router row | EM, F1, accuracy, steps, time | Pre-answer routing on a question-only signal. Its silver labels ("which strategy got it right, ties go to the cheaper one") are a hindsight-oracle construction like ours. Its oracle row (HotpotQA EM 51.2 vs 42.0 for the learned router, FLAN-T5-XL) shows routing headroom is large and hard to capture. Open-domain HotpotQA. | Full text (HTML); later sections partly via extraction |
| **Self-RAG** (Asai et al., ICLR 2024) | Can one LM learn when to retrieve and critique its own outputs? | Trained reflection tokens (Retrieve, IsRel, IsSup, IsUse) | Retrieve or not, per segment; rank candidates by critique scores | **During** generation | Ablations without the critic or retrieval † | Accuracy, FActScore, citation P/R † | A learned, generator-internal retrieval decision. We use no fine-tuning and keep the diagnostic separate from the generator, so retrieve vs reconsider can be compared directly. HotpotQA is not used. | First ~40% verbatim; results tables † |
| **FLARE** (Jiang et al., EMNLP 2023) | When and what to retrieve during long-form generation | Token probability below θ in a drafted next sentence | Accept the draft, or retrieve with a masked draft or generated question and regenerate | **During / after a draft**: retrieval fires after a tentative answer sentence | Compared with single-time, previous-window, and question-decomposition retrieval | EM/F1 (2Wiki), others | Closest in timing: the draft-then-retrieve structure matches our post-answer setting, but the trigger is token confidence. FLARE is the canonical **confidence-triggered retrieval**, so our confidence-only baseline is a FLARE-like policy reduced to one decision. HotpotQA is not used. | First ~40% verbatim |
| **CRAG** (Yan et al., 2024) | Make RAG robust to bad retrieval | T5-large retrieval evaluator scores each (q, doc) | Correct (refine docs) / Incorrect (web search) / Ambiguous (both) | **Before** generation | Ablations of each action †; compute overhead † | Accuracy, FactScore on PopQA, Bio, PubHealth, ARC | A per-document **relevance** signal triggers corrective retrieval. Relevance is not sufficiency (a relevant passage can still leave a hop missing). No same-evidence reconsideration arm. | Method and main table verbatim; thresholds † |
| **AutoLibra** (Zhu et al., arXiv 2505.02820) | Induce interpretable agent-evaluation metrics from open-ended feedback | LLM-induced behaviour metrics | Metrics used to steer prompt optimisation † | N/A | Coverage/redundancy meta-evaluation; human agreement on grounding/judging | Metric coverage, task success † | **Conceptual motivation only.** Its metrics describe *what goes wrong*. Whether a metric points to the right fix is the gap our H1 vs H2/H3 distinction targets. Not a technical baseline. | Sections 1–4 verbatim; Section 5 † |
| **Intrinsic self-correction** (e.g., Huang et al., ICLR 2024, "LLMs cannot self-correct reasoning yet") | Does asking a model to review its own answer, without external feedback, help? | None (always reconsider) | Reconsider/revise | After | Matched-call comparisons with self-consistency | Accuracy (incl. HotpotQA) | Predicts that our **reconsider** arm may harm as often as it helps. This is why we report harm alongside recovery and include a fresh-sample control. *Not re-read in this pass; check the details before citing.* | **Not yet read** |
| **Causal LLM routing / off-policy evaluation** (e.g., arXiv 2505.16037; survey 2605.25998) | Learn per-query routing from logged or observational outcomes | Predicted per-action outcomes | Choose a model/strategy per query | Before | Regret, bias correction for logging policy | Regret, accuracy | Our design runs **every** arm on every question (full-information outcomes), so we avoid off-policy bias by construction, and policy evaluation is a simple paired comparison. These works frame the H2 "differential benefit" estimand. | Abstracts only |
| X-Router, RTTC, "Learning When to Think" (2025–26) | Allocate test-time compute across retrieval / reasoning / adaptation | Learned routers, reward models | Retrieval vs reasoning depth vs TTT | Mostly before | Cost-aware utilities | Accuracy vs cost | Broader framing of retrieval-vs-reasoning allocation. They all train routers; we test whether a single interpretable diagnostic carries the signal. | Search snippets only |

## Novelty assessment (honest)

* **H1 (sufficiency predicts initial error) is established.** Sufficient Context
  shows sufficiency adds information beyond confidence when predicting
  hallucination. We test H1 only as a sanity check and claim no novelty for it.
* **Sufficiency-driven retrieval exists** (S2G-RAG, and conceptually CRAG and
  Self-RAG). Those systems use sufficiency or relevance to decide *whether to
  retrieve*, judged by end-to-end pipeline accuracy.
* **What we did not find:** a controlled study that (a) fixes one initial
  answer, (b) runs retrieve-more and reconsider-with-same-evidence from that same
  state with a matched prompt and call budget, plus a fresh-sample control, and
  (c) asks whether sufficiency predicts the **difference** between those arms
  (prescriptive value), separately from predicting error (predictive value),
  and (d) whether that beats confidence-only routing at matched budget.
  Sufficient Context's own limitations section names this as untested.
* **Positioning we recommend:** *a controlled, small-scale extension of the
  Sufficient Context line, from selective abstention to post-answer intervention
  selection*. We should not claim to have introduced sufficiency diagnostics
  or sufficiency-guided retrieval. The defensible contribution is the paired,
  budget-matched design and the predictive-vs-prescriptive distinction. A null
  or negative H2/H3 result is informative under that framing.
* **Caveat about our setting:** in the HotpotQA distractor setting the ten
  candidates always include both gold paragraphs, so "additional retrieval" is
  a bounded re-rank of a small pool, not open-domain search. This makes the
  retrieve arm unusually likely to add gold evidence relative to open-domain
  RAG. That helps internal validity and limits external validity.

## Still to read before the report is written

1. Huang et al. 2024 (intrinsic self-correction), full text.
2. Sufficient Context Appendix C.1 (autorater prompt), to state precisely how our rubric differs.
3. One recent corrective/verification paper on evidence-grounded answer revision
   (e.g., the SAFE verifier, arXiv 2604.01993), to check for a retrieve-vs-revise comparison.

## Sources

- https://arxiv.org/abs/2411.06037
- https://aclanthology.org/2026.acl-long.1185/
- https://arxiv.org/abs/2512.06476
- https://arxiv.org/abs/2403.14403
- https://arxiv.org/abs/2310.11511
- https://arxiv.org/abs/2305.06983
- https://arxiv.org/abs/2401.15884
- https://arxiv.org/abs/2505.02820
- https://arxiv.org/abs/2505.16037
- https://arxiv.org/abs/2501.04899
- https://arxiv.org/abs/2604.01993
