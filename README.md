# ample

A signal that predicts when a model's answer is wrong does not necessarily
identify which corrective action will fix it. This project asks whether a
model-rated *evidence-sufficiency* score (how completely the passages a
retrieval-augmented model saw support an answer) identifies the questions on
which additional retrieval helps, and whether it improves the allocation of
retrieval beyond the model's own confidence. On 200 held-out HotpotQA
questions, every intervention (keep the answer, resample, reconsider with the
same evidence, retrieve more evidence) was run on every question, so all
policies are compared on the same paired outcomes.

![Held-out exact match against estimated tokens per question for the confidence-only and combined allocation policies](figures/accuracy_cost.png)

The report: https://gpurvisnm-cmyk.github.io/ample/ (source in `site/`,
built with `python scripts/build_site.py`; PDF in `site/ample.pdf`). The
protocol, with every amendment and its timing, is `PROTOCOL.md`.

## Result (200 held-out HotpotQA questions, Qwen 3.5 9B)

| arm | EM | F1 | corrected | made incorrect |
|---|---|---|---|---|
| retain initial answer | 43.5% | 0.545 | – | – |
| fresh sample | 43.5% | 0.534 | 7/113 | 7/87 |
| reconsider (same evidence) | 43.0% | 0.533 | 5/113 | 6/87 |
| retrieve (+2 passages) | 57.5% | 0.703 | 30/113 | 2/87 |

Prespecified analyses:

- **Retrieval benefit was heterogeneous.** All 30 retrieval corrections came
  from questions with sufficiency scores of 0–2 of 4; among the 48 questions
  rated 4, retrieval changed the correctness of no answer. Retrieve minus
  reconsider: +22.8 pp (95% CI +15.7 to +29.9) for scores 0–1, 0 for score 4.
- **Primary endpoint** (retrieval for 50% of questions, the rest keep their
  answer): sufficiency-then-confidence 55.5% vs answer log-probability alone
  55.0%; +0.5 pp, 95% CI −1.0 to +2.0, exact McNemar p = 1.0. The interval
  excludes the prospectively specified 5 pp minimum effect.
- **Why heterogeneity did not improve allocation.** 127 of 200 questions
  scored 0–1 and retrieval rarely harmed, so the two policies selected 82 of
  the same 100 questions and differed in correctness on 3.

Post hoc:

- **Universal retrieval: higher observed accuracy at lower estimated cost.**
  Retrieving for every question scored 57.5%, against 55.5% for the
  sufficiency-guided policy (+2.0 pp, 95% CI −0.5 to +4.5, p = 0.22; the
  interval includes zero), with about 1,230 prompt and 36 generated tokens per
  question against about 1,410 and 105. The sufficiency assessment costs more
  than the retrieval it avoids (`scripts/cost_comparison.py`).

The sufficiency rubric was not validated against human ratings; a second
language model rated 30 development items, of which 28 have a paired scorer
rating (quadratic-weighted κ = 0.69). Other limitations, including the
bounded ten-candidate retrieval setting, are in section 10 of the report.

Raw records: `results/evaluation/` (every model call with its prompt,
output and timing), `results/development/`, `results/pilot*/`.

## Running it

Requires Python 3.11+ and, for new inference, Ollama with `qwen3.5:9b`.
The reported runs used Ollama 0.40.18 on macOS (Apple M3, 16 GB of memory).

```bash
python -m venv .venv && .venv/bin/pip install -r requirements-lock.txt
.venv/bin/python -m pytest -q
.venv/bin/python scripts/prepare_data.py            # checksum-verified HotpotQA, frozen splits
.venv/bin/python scripts/release_eval_gold.py       # held-out gold; refuses on a modified tree
.venv/bin/python scripts/analyze.py evaluation eval # recompute every prespecified number
.venv/bin/python scripts/cost_comparison.py         # post hoc accuracy and cost per policy
.venv/bin/python scripts/make_figures.py && .venv/bin/python scripts/build_site.py --pdf
```

Rerunning inference (about 2.5 h) uses
`scripts/run_inference.py configs/evaluation.yaml`. Local inference is not
bitwise reproducible; reruns should match in distribution.

## Layout

```
PROTOCOL.md       protocol, amendments A1–A5, freeze
src/ample/        retrieval, prompts, model client, runner, scoring, statistics, policies
prompts/          prompt templates
configs/          data and inference configuration
scripts/          data preparation, inference, fitting, analysis, figures, report
data/frozen/      splits, frozen inference config and protocol hashes
results/          raw calls and episodes per split, fitted policies, analysis
annotation/       sufficiency rating packet and ratings
site/             report source and PDF
tests/            leakage, retrieval, parsing, runner, statistics and policy tests
```

## Data

HotpotQA is CC BY-SA 4.0; passages quoted in `annotation/` and `results/`
come from it.

## Citation

See `CITATION.cff`.

## Licence

MIT. See `LICENSE`.
