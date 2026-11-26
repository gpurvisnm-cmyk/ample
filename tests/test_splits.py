import json
from pathlib import Path

from ample.data import Paragraph, QuestionInput, sample_splits

ROOT = Path(__file__).resolve().parents[1]


def _q(i, text):
    return QuestionInput(f"id{i:03d}", text, (Paragraph("t", ("s",)),))


def test_sampling_is_reproducible_and_disjoint():
    qs = [_q(i, f"question number {i} about topic {i * 7}") for i in range(100)]
    a, _ = sample_splits(qs, {"p": 5, "d": 10, "e": 20}, seed=3)
    b, _ = sample_splits(list(reversed(qs)), {"p": 5, "d": 10, "e": 20}, seed=3)
    assert a == b
    ids = [x for v in a.values() for x in v]
    assert len(ids) == len(set(ids)) == 35


def test_near_duplicates_are_skipped():
    qs = [_q(0, "who wrote the book dune"), _q(1, "who wrote the book dune ?"), _q(2, "capital of peru")]
    splits, meta = sample_splits(qs, {"a": 3}, seed=0)  # only 2 non-duplicates exist
    assert len(splits["a"]) == 2
    assert len(meta["skipped_near_duplicates"]) == 1


def test_frozen_splits_integrity():
    d = json.loads((ROOT / "data/frozen/splits.json").read_text())["splits"]
    assert {k: len(v) for k, v in d.items()} == {"pilot": 20, "dev": 40, "eval": 200}
    allids = [x for v in d.values() for x in v]
    assert len(allids) == len(set(allids))
