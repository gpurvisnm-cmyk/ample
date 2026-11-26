"""Evaluation-only view: answers, supporting facts, question type.

Only evaluation and retrospective-analysis code may import this module.
"""

from __future__ import annotations

from dataclasses import asdict, dataclass

from ample.data import Paragraph, QuestionInput


@dataclass(frozen=True)
class GoldRecord:
    qid: str
    answer: str
    qtype: str  # "bridge" or "comparison"
    level: str
    supporting_facts: tuple[tuple[str, int], ...]  # (paragraph title, sentence index)


def split_row(row: dict) -> tuple[QuestionInput, GoldRecord]:
    """Separate one raw HotpotQA row into the inference view and the gold view."""
    ctx = row["context"]
    candidates = tuple(
        Paragraph(title=t, sentences=tuple(s)) for t, s in zip(ctx["title"], ctx["sentences"])
    )
    sf = row["supporting_facts"]
    inp = QuestionInput(qid=row["id"], question=row["question"], candidates=candidates)
    gold = GoldRecord(
        qid=row["id"],
        answer=row["answer"],
        qtype=row["type"],
        level=row["level"],
        supporting_facts=tuple(zip(sf["title"], sf["sent_id"])),
    )
    return inp, gold


def gold_to_json(g: GoldRecord) -> dict:
    d = asdict(g)
    d["supporting_facts"] = [list(x) for x in g.supporting_facts]
    return d


def gold_from_json(d: dict) -> GoldRecord:
    return GoldRecord(
        qid=d["qid"],
        answer=d["answer"],
        qtype=d["qtype"],
        level=d["level"],
        supporting_facts=tuple((t, int(i)) for t, i in d["supporting_facts"]),
    )
