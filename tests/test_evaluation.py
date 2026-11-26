from ample.evaluation import exact_match_score, f1_score, normalize_answer, supporting_recall
from ample.gold import GoldRecord


def test_normalize_matches_official_rules():
    assert normalize_answer("The  Beatles!") == "beatles"
    assert normalize_answer("an Apple, a day") == "apple day"
    assert normalize_answer("U.S.A.") == "usa"


def test_exact_match():
    assert exact_match_score("the Eiffel Tower", "Eiffel Tower")
    assert not exact_match_score("Eiffel", "Eiffel Tower")


def test_f1_partial_and_yes_no_rule():
    f1, p, r = f1_score("Eiffel", "Eiffel Tower")
    assert (p, r) == (1.0, 0.5) and abs(f1 - 2 / 3) < 1e-12
    assert f1_score("yes", "no")[0] == 0.0
    assert f1_score("yes it is", "yes")[0] == 0.0  # official special case
    assert f1_score("no", "no")[0] == 1.0


def test_supporting_recall():
    g = GoldRecord("q", "x", "bridge", "hard", (("A", 0), ("A", 2), ("B", 1)))
    r = supporting_recall(["A", "C"], g)
    assert r["paragraph_recall"] == 0.5
    assert abs(r["sentence_recall"] - 2 / 3) < 1e-12
