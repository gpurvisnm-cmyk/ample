"""HotpotQA loading, split sampling, and the input/gold separation.

Two record types are kept strictly apart:

* ``QuestionInput`` holds what inference may see: id, question text, and the
  ten candidate paragraphs. It has no answer, supporting facts, or question type.
* ``GoldRecord`` (in ``ample.gold``) holds evaluation-only fields. Inference
  code never imports that module (enforced by tests/test_leakage.py).
"""

from __future__ import annotations

import json
import random
import re
from dataclasses import dataclass
from pathlib import Path


@dataclass(frozen=True)
class Paragraph:
    title: str
    sentences: tuple[str, ...]


@dataclass(frozen=True)
class QuestionInput:
    qid: str
    question: str
    candidates: tuple[Paragraph, ...]


def load_parquet_rows(path: str | Path) -> list[dict]:
    import pyarrow.parquet as pq

    return pq.read_table(path).to_pylist()


# ---------------------------------------------------------------- splitting

_TOKEN = re.compile(r"[a-z0-9]+")


def question_tokens(text: str) -> frozenset[str]:
    return frozenset(_TOKEN.findall(text.lower()))


def jaccard(a: frozenset[str], b: frozenset[str]) -> float:
    if not a and not b:
        return 1.0
    return len(a & b) / len(a | b)


def sample_splits(
    inputs: list[QuestionInput],
    sizes: dict[str, int],
    seed: int,
    near_dup_threshold: float = 0.8,
) -> tuple[dict[str, list[str]], dict]:
    """Shuffle all ids with ``seed`` and fill splits in order.

    A candidate is skipped if its question token set has Jaccard similarity
    >= ``near_dup_threshold`` with any already selected question. Selection
    never looks at answers or model outputs.
    """
    order = sorted(inputs, key=lambda q: q.qid)  # canonical order before shuffling
    rng = random.Random(seed)
    rng.shuffle(order)

    selected: list[QuestionInput] = []
    selected_tokens: list[frozenset[str]] = []
    skipped: list[dict] = []
    need = sum(sizes.values())
    for q in order:
        if len(selected) == need:
            break
        toks = question_tokens(q.question)
        clash = next(
            (s.qid for s, t in zip(selected, selected_tokens) if jaccard(toks, t) >= near_dup_threshold),
            None,
        )
        if clash is not None:
            skipped.append({"qid": q.qid, "near_duplicate_of": clash})
            continue
        selected.append(q)
        selected_tokens.append(toks)

    splits: dict[str, list[str]] = {}
    i = 0
    for name, n in sizes.items():
        splits[name] = [q.qid for q in selected[i : i + n]]
        i += n
    meta = {"seed": seed, "near_dup_threshold": near_dup_threshold, "skipped_near_duplicates": skipped}
    return splits, meta


# ---------------------------------------------------------------- persistence


def input_to_json(q: QuestionInput) -> dict:
    return {
        "qid": q.qid,
        "question": q.question,
        "candidates": [{"title": p.title, "sentences": list(p.sentences)} for p in q.candidates],
    }


def input_from_json(d: dict) -> QuestionInput:
    return QuestionInput(
        qid=d["qid"],
        question=d["question"],
        candidates=tuple(Paragraph(c["title"], tuple(c["sentences"])) for c in d["candidates"]),
    )


def write_jsonl(path: str | Path, rows: list[dict]) -> None:
    path = Path(path)
    path.parent.mkdir(parents=True, exist_ok=True)
    with path.open("w") as f:
        for r in rows:
            f.write(json.dumps(r, ensure_ascii=False, sort_keys=True) + "\n")


def read_jsonl(path: str | Path) -> list[dict]:
    with Path(path).open() as f:
        return [json.loads(line) for line in f if line.strip()]


def load_inputs(path: str | Path) -> list[QuestionInput]:
    """Load the inference-side view of a split. Never contains gold fields."""
    return [input_from_json(d) for d in read_jsonl(path)]
