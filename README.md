# ample

After a retrieval-augmented model has answered, should it keep the answer,
reconsider it, or fetch more evidence? This project asks whether a
model-rated *evidence-sufficiency* score (how completely the passages the
model saw support an answer) helps decide which questions get extra
retrieval, beyond the model's own confidence. Every intervention is run on
every question, so policies are compared on the same paired outcomes.

The report, with the full method:
https://gpurvisnm-cmyk.github.io/ample/ (source in `site/`, built with
`python scripts/build_site.py`). A PDF of the same text is `site/ample.pdf`. The protocol, with every
amendment and when it was made, is `PROTOCOL.md`.

## Result (200 held-out HotpotQA questions, Qwen 3.5 9B)

| arm | EM | F1 | fixed | broke |
|---|---|---|---|---|
| retain initial answer | 43.5% | 0.545 | – | – |
| fresh sample | 43.5% | 0.534 | 7/113 | 7/87 |
| reconsider (same evidence) | 43.0% | 0.533 | 5/113 | 6/87 |
| retrieve (+2 passages) | 57.5% | 0.703 | 30/113 | 2/87 |

- **Primary endpoint** (retrieval for 50% of questions, the rest keep their
  answer): sufficiency-then-confidence 55.5% vs answer log-probability alone
  55.0%. +0.5 pp, 95% CI −1.0 to +2.0, 3 discordant questions, exact McNemar
  p = 1.0. The interval excludes the prospectively specified 5 pp minimum
  effect.
- **Sufficiency marks where retrieval helps.** All 30 retrieval gains came
  from questions rated 0–2 of 4; retrieval never changed a question rated 4
  (n = 48). Retrieve minus reconsider: +22.8 pp (CI +15.7 to +29.9) for
  ratings 0–1, 0 for rating 4.
- **Why that did not improve allocation.** 127 of 200 questions were rated
  0–1 and retrieval almost never harmed, so both policies picked 82 of the
  same 100 questions.
- **Always retrieving was better and cheaper.** Retrieving for every
  question scored 57.5%, against 55.5% for the sufficiency-guided policy
  (+2.0 pp, 95% CI −0.5 to +4.5, p = 0.22), at a lower estimated cost: about
  1,230 prompt and 36 generated tokens per question (16 s on an M3) against
  about 1,410 and 105 (24 s). The sufficiency check costs more than the
  retrievals it saves (post hoc; `scripts/cost_comparison.py`).
- **Not validated against people.** The planned blind human rating of the
  sufficiency rubric was not done; a second language model's ratings are
  reported instead, as model–model agreement only (quadratic-weighted
  κ = 0.69 on 28 paired ratings; 2 of the 30 rated items have no scorer
  rating).

Raw records: `results/evaluation/` (every model call with its prompt,
output and timing), `results/development/`, `results/pilot*/`.

## Running it

Requires Python 3.11+ and, for new inference, Ollama with `qwen3.5:9b`.
Results above used macOS on an M3 with 16 GB of memory and Ollama 0.40.18.

```bash
python -m venv .venv && .venv/bin/pip install -r requirements-lock.txt
.venv/bin/python -m pytest -q
.venv/bin/python scripts/prepare_data.py            # checksum-verified HotpotQA, frozen splits
.venv/bin/python scripts/release_eval_gold.py       # held-out gold; refuses on a modified tree
.venv/bin/python scripts/analyze.py evaluation eval # recompute every number from shipped calls
.venv/bin/python scripts/cost_comparison.py      # post hoc accuracy and cost per policy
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
