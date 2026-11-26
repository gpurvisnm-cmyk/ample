"""Deterministic Okapi BM25 over each question's ten candidate paragraphs.

IDF statistics come from a fixed background collection: every candidate
paragraph in the HotpotQA distractor validation file, deduplicated by title.
Per-question IDF over only ten paragraphs is too noisy to be useful. The
background collection contains no answers or supporting-fact labels.

Ties are broken by the paragraph's original position in the candidate list.
"""

from __future__ import annotations

import json
import math
import re
from collections import Counter
from dataclasses import dataclass
from pathlib import Path

from ample.data import Paragraph, QuestionInput

K1 = 1.5
B = 0.75

_TOKEN = re.compile(r"[a-z0-9]+")
STOPWORDS = frozenset(
    """a an and are as at be by did do does for from had has have he her his in is it its
    of on or she that the their they this to was were what when where which who whom whose
    why with how than then there these those also into""".split()
)


def tokenize(text: str) -> list[str]:
    return [t for t in _TOKEN.findall(text.lower()) if t not in STOPWORDS]


def paragraph_text(p: Paragraph) -> str:
    return p.title + " " + " ".join(p.sentences)


@dataclass(frozen=True)
class IdfTable:
    n_docs: int
    avgdl: float
    df: dict[str, int]

    def idf(self, term: str) -> float:
        n = self.df.get(term, 0)
        return math.log(1.0 + (self.n_docs - n + 0.5) / (n + 0.5))

    def to_json(self) -> dict:
        return {"n_docs": self.n_docs, "avgdl": self.avgdl, "df": dict(sorted(self.df.items()))}

    @classmethod
    def from_json(cls, d: dict) -> "IdfTable":
        return cls(n_docs=d["n_docs"], avgdl=d["avgdl"], df=d["df"])

    @classmethod
    def load(cls, path: str | Path) -> "IdfTable":
        return cls.from_json(json.loads(Path(path).read_text()))


def build_idf(paragraphs: list[Paragraph]) -> IdfTable:
    seen: dict[str, Paragraph] = {}
    for p in paragraphs:
        seen.setdefault(p.title, p)
    df: Counter[str] = Counter()
    total_len = 0
    for title in sorted(seen):
        toks = tokenize(paragraph_text(seen[title]))
        total_len += len(toks)
        df.update(set(toks))
    n = len(seen)
    return IdfTable(n_docs=n, avgdl=total_len / max(n, 1), df=dict(df))


def bm25_scores(query: str, paragraphs: tuple[Paragraph, ...], idf: IdfTable) -> list[float]:
    q_terms = tokenize(query)
    scores = []
    for p in paragraphs:
        toks = tokenize(paragraph_text(p))
        tf = Counter(toks)
        dl = len(toks)
        s = 0.0
        for t in q_terms:
            f = tf.get(t, 0)
            if f:
                s += idf.idf(t) * f * (K1 + 1) / (f + K1 * (1 - B + B * dl / idf.avgdl))
        scores.append(s)
    return scores


@dataclass(frozen=True)
class Ranking:
    order: tuple[int, ...]  # candidate indices, best first
    scores: tuple[float, ...]  # score per candidate index (original order)


def rank(q: QuestionInput, idf: IdfTable) -> Ranking:
    scores = bm25_scores(q.question, q.candidates, idf)
    # Sort by descending score, then ascending original index (deterministic ties).
    order = sorted(range(len(scores)), key=lambda i: (-round(scores[i], 9), i))
    # Distinct paragraphs only: drop later candidates with an identical title.
    seen: set[str] = set()
    distinct = []
    for i in order:
        title = q.candidates[i].title
        if title in seen:
            continue
        seen.add(title)
        distinct.append(i)
    return Ranking(order=tuple(distinct), scores=tuple(scores))


@dataclass(frozen=True)
class RetrievalResult:
    initial: tuple[int, ...]
    additional: tuple[int, ...]
    ranking: Ranking


_PAREN = re.compile(r"\s*\([^)]*\)\s*$")


def title_variants(title: str) -> set[str]:
    """Lowercased title, plus the title without a trailing disambiguator,
    e.g. "Doctor Strange (2016 film)" -> {"doctor strange (2016 film)", "doctor strange"}."""
    t = title.lower().strip()
    out = {t}
    stripped = _PAREN.sub("", t).strip()
    if len(stripped) >= 3:
        out.add(stripped)
    return out


def mentioned_in(title: str, text: str) -> bool:
    text = text.lower()
    return any(re.search(r"(?<![a-z0-9])" + re.escape(v) + r"(?![a-z0-9])", text) for v in title_variants(title))


def retrieve(
    q: QuestionInput,
    idf: IdfTable,
    k_initial: int = 2,
    k_additional: int = 2,
    additional_mode: str = "link_then_bm25",
) -> RetrievalResult:
    """Initial evidence: BM25 top-k on the question.

    Additional evidence ("link_then_bm25", amendment A1): remaining candidates
    whose title is mentioned in the initial passages come first (in BM25
    order), then the rest in BM25 order. This mimics following entity links
    from the evidence already read. "bm25" mode keeps the original ranks 3-4.
    """
    r = rank(q, idf)
    initial = r.order[:k_initial]
    remaining = [i for i in r.order if i not in initial]
    if additional_mode == "bm25":
        pool = remaining
    elif additional_mode == "link_then_bm25":
        text = " ".join(paragraph_text(q.candidates[i]) for i in initial)
        linked = [i for i in remaining if mentioned_in(q.candidates[i].title, text)]
        pool = linked + [i for i in remaining if i not in linked]
    else:
        raise ValueError(additional_mode)
    return RetrievalResult(initial=initial, additional=tuple(pool[:k_additional]), ranking=r)


# ------------------------------------------------ cheap no-LLM diagnostics


def rank_margin(r: Ranking, k_initial: int = 2) -> float:
    """Score of the last included passage minus the best excluded passage.

    Large margin: the initial evidence is clearly separated from the rest.
    """
    if len(r.order) <= k_initial:
        return float("inf")
    return r.scores[r.order[k_initial - 1]] - r.scores[r.order[k_initial]]


def question_term_coverage(q: QuestionInput, passage_ids: tuple[int, ...]) -> float:
    """Fraction of distinct question content terms that appear in the passages."""
    q_terms = set(tokenize(q.question))
    if not q_terms:
        return 1.0
    ev: set[str] = set()
    for i in passage_ids:
        ev.update(tokenize(paragraph_text(q.candidates[i])))
    return len(q_terms & ev) / len(q_terms)
