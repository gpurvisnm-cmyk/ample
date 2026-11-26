"""Answer scoring, ported from the official HotpotQA evaluation script
(hotpot_evaluate_v1.py: normalize_answer, exact_match_score, f1_score).

Retrospective retrieval audits that use supporting-fact annotations also
live here, because they need gold data. Nothing in this module is used to
make routing decisions.
"""

from __future__ import annotations

import re
import string
from collections import Counter

from ample.gold import GoldRecord


def normalize_answer(s: str) -> str:
    def remove_articles(text):
        return re.sub(r"\b(a|an|the)\b", " ", text)

    def white_space_fix(text):
        return " ".join(text.split())

    def remove_punc(text):
        exclude = set(string.punctuation)
        return "".join(ch for ch in text if ch not in exclude)

    def lower(text):
        return text.lower()

    return white_space_fix(remove_articles(remove_punc(lower(s))))


def f1_score(prediction: str, ground_truth: str) -> tuple[float, float, float]:
    """Returns (f1, precision, recall), matching the official script."""
    normalized_prediction = normalize_answer(prediction)
    normalized_ground_truth = normalize_answer(ground_truth)
    zero = (0.0, 0.0, 0.0)
    if normalized_prediction in ["yes", "no", "noanswer"] and normalized_prediction != normalized_ground_truth:
        return zero
    if normalized_ground_truth in ["yes", "no", "noanswer"] and normalized_prediction != normalized_ground_truth:
        return zero
    prediction_tokens = normalized_prediction.split()
    ground_truth_tokens = normalized_ground_truth.split()
    common = Counter(prediction_tokens) & Counter(ground_truth_tokens)
    num_same = sum(common.values())
    if num_same == 0:
        return zero
    precision = num_same / len(prediction_tokens)
    recall = num_same / len(ground_truth_tokens)
    f1 = (2 * precision * recall) / (precision + recall)
    return f1, precision, recall


def exact_match_score(prediction: str, ground_truth: str) -> bool:
    return normalize_answer(prediction) == normalize_answer(ground_truth)


def score_answer(prediction: str, gold: GoldRecord) -> dict:
    return {"em": int(exact_match_score(prediction, gold.answer)), "f1": f1_score(prediction, gold.answer)[0]}


def supporting_recall(titles: list[str], gold: GoldRecord) -> dict:
    """Paragraph- and sentence-level recall of annotated supporting facts."""
    gold_titles = {t for t, _ in gold.supporting_facts}
    present = set(titles)
    para = len(gold_titles & present) / len(gold_titles) if gold_titles else 1.0
    sents = [sf for sf in gold.supporting_facts if sf[0] in present]
    sent = len(sents) / len(gold.supporting_facts) if gold.supporting_facts else 1.0
    return {"paragraph_recall": para, "sentence_recall": sent, "n_gold_paragraphs": len(gold_titles)}


def score_episode(ep: dict, gold: GoldRecord) -> dict:
    ret = ep["retrieval"]
    out = {"qid": ep["qid"], "qtype": gold.qtype}
    for name, iv in ep["interventions"].items():
        out[name] = score_answer(iv["answer"], gold)
    init_titles = ret["initial_titles"]
    all_titles = init_titles + ret["additional_titles"]
    r0 = supporting_recall(init_titles, gold)
    r1 = supporting_recall(all_titles, gold)
    gold_titles = {t for t, _ in gold.supporting_facts}
    out["retrieval_audit"] = {
        "initial": r0,
        "after_additional": r1,
        "additional_adds_gold": bool(set(ret["additional_titles"]) & gold_titles),
        "additional_all_distractors": not (set(ret["additional_titles"]) & gold_titles),
    }
    return out
