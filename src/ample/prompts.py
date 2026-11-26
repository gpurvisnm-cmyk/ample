"""Prompt construction and output schemas.

Every function here takes only inference-side inputs (QuestionInput,
passage indices, and earlier model outputs). Nothing here can see gold data.
"""

from __future__ import annotations

import hashlib
from pathlib import Path

from ample.data import QuestionInput

PROMPT_DIR = Path(__file__).resolve().parents[2] / "prompts"
MAX_WORDS_PER_PARAGRAPH = 300


def _template(name: str) -> str:
    return (PROMPT_DIR / f"{name}.txt").read_text()


def template_hashes() -> dict[str, str]:
    return {
        p.stem: hashlib.sha256(p.read_bytes()).hexdigest()[:12] for p in sorted(PROMPT_DIR.glob("*.txt"))
    }


def format_passages(q: QuestionInput, passage_ids: tuple[int, ...]) -> tuple[str, bool]:
    """Render passages as [P1] title + (P1.s) sentences. Returns (text, truncated?).

    Passage labels follow presentation order, so the first two passages are
    labelled P1 and P2 in every prompt and additional passages continue as P3, P4.
    """
    blocks = []
    truncated = False
    for n, idx in enumerate(passage_ids, start=1):
        p = q.candidates[idx]
        lines = [f"[P{n}] {p.title}"]
        words = 0
        for s_id, sent in enumerate(p.sentences):
            sent = sent.strip()
            if not sent:
                continue
            w = len(sent.split())
            if words + w > MAX_WORDS_PER_PARAGRAPH:
                truncated = True
                break
            words += w
            lines.append(f"(P{n}.{s_id}) {sent}")
        blocks.append("\n".join(lines))
    return "\n\n".join(blocks), truncated


def _messages(user: str) -> list[dict]:
    return [
        {"role": "system", "content": _template("system").strip()},
        {"role": "user", "content": user.strip()},
    ]


def answer_messages(q: QuestionInput, passage_ids: tuple[int, ...]) -> list[dict]:
    """Initial answer and the fresh-answer intervention (identical prompt)."""
    passages, _ = format_passages(q, passage_ids)
    return _messages(_template("answer").format(passages=passages, question=q.question))


def reconsider_messages(q: QuestionInput, passage_ids: tuple[int, ...], previous_answer: str) -> list[dict]:
    """Reconsider (initial passages) and retrieve (initial + new passages).

    The two interventions use this same template; only ``passage_ids`` differs.
    """
    passages, _ = format_passages(q, passage_ids)
    prev = previous_answer.strip() or "(no answer)"
    prev = prev.replace('"', "'")
    return _messages(
        _template("reconsider").format(passages=passages, question=q.question, previous_answer=prev)
    )


def sufficiency_messages(q: QuestionInput, passage_ids: tuple[int, ...]) -> list[dict]:
    passages, _ = format_passages(q, passage_ids)
    return _messages(_template("sufficiency").format(passages=passages, question=q.question))


ANSWER_SCHEMA = {
    "type": "object",
    "properties": {
        "answer": {"type": "string"},
        "confidence": {"type": "integer", "minimum": 0, "maximum": 100},
    },
    "required": ["answer", "confidence"],
}

SUFFICIENCY_SCHEMA = {
    "type": "object",
    "properties": {
        "missing_information": {"type": "string"},
        "explanation": {"type": "string"},
        "score": {"type": "integer", "enum": [0, 1, 2, 3, 4]},
        "label": {"type": "string", "enum": ["insufficient", "uncertain", "sufficient"]},
    },
    "required": ["missing_information", "explanation", "score", "label"],
}
