import sys
from pathlib import Path

sys.path.insert(0, str(Path(__file__).resolve().parents[1] / "src"))

from ample.data import Paragraph, QuestionInput  # noqa: E402


def make_question(qid="q1"):
    cands = (
        Paragraph("Alpha Band", ("Alpha Band is a rock band from Leeds.", "It formed in 1999.")),
        Paragraph("Beta City", ("Beta City is a town.", "It has a river.")),
        Paragraph("Leeds", ("Leeds is a city in England.", "Leeds has a university.")),
        Paragraph("Gamma", ("Gamma is a letter.",)),
        Paragraph("Delta Band", ("Delta Band is a rock band.", "Delta formed in 2001.")),
    )
    return QuestionInput(qid=qid, question="In what year did the rock band from Leeds form?", candidates=cands)
