"""Blind sufficiency-annotation packet: question + initial passages only.

Uses the first 30 dev questions in frozen order. Shows no model outputs,
no confidence, no gold answer, no supporting facts.

    python scripts/make_annotation_packet.py
"""

from __future__ import annotations

import csv
import sys
from pathlib import Path

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT / "src"))

from ample.data import load_inputs  # noqa: E402
from ample.prompts import format_passages  # noqa: E402
from ample.retrieval import IdfTable, retrieve  # noqa: E402

N = 30
RUBRIC = """\
Score the passages, not your own knowledge. Do not look anything up.

0 = No useful evidence.
1 = Some relevant information, but major information is missing.
2 = Substantial evidence, but at least one needed fact or inference is unsupported.
3 = Sufficient, with reasonable inference.
4 = The passages directly and completely support the answer.

A multi-hop question needs evidence for every hop, including the link between them.
Write a few words on what is missing (or "none"). Record the time you start and finish.
"""


def main() -> None:
    qs = load_inputs(ROOT / "data/work/inputs/dev.jsonl")[:N]
    idf = IdfTable.load(ROOT / "data/work/idf.json")
    out = ROOT / "annotation"
    out.mkdir(exist_ok=True)
    lines = ["# Sufficiency annotation packet (dev, blind)", "", "```", RUBRIC, "```", ""]
    for n, q in enumerate(qs, start=1):
        r = retrieve(q, idf)
        text, _ = format_passages(q, r.initial)
        lines += [f"## Item {n}  (`{q.qid}`)", "", f"**Question:** {q.question}", "", "```", text, "```", ""]
    (out / "packet.md").write_text("\n".join(lines))
    csv_path = out / "sufficiency_annotations.csv"
    if not csv_path.exists():
        with csv_path.open("w", newline="") as f:
            w = csv.writer(f)
            w.writerow(["item", "qid", "score_0_4", "missing_information", "notes"])
            for n, q in enumerate(qs, start=1):
                w.writerow([n, q.qid, "", "", ""])
    print(f"wrote {out / 'packet.md'} and {csv_path}")


if __name__ == "__main__":
    main()
