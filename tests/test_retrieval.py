from conftest import make_question

from ample.data import Paragraph
from ample.retrieval import build_idf, rank, retrieve, tokenize


def _idf(q):
    return build_idf(list(q.candidates))


def test_deterministic_ranking():
    q = make_question()
    idf = _idf(q)
    assert rank(q, idf) == rank(q, idf)
    assert retrieve(q, idf).initial[0] == 0  # "Alpha Band ... rock band from Leeds" ranks first


def test_initial_and_additional_are_disjoint_and_distinct():
    q = make_question()
    r = retrieve(q, _idf(q), 2, 2)
    assert len(r.initial) == 2 and len(r.additional) == 2
    assert not set(r.initial) & set(r.additional)
    titles = [q.candidates[i].title for i in r.initial + r.additional]
    assert len(set(titles)) == len(titles)


def test_duplicate_titles_are_skipped():
    q = make_question()
    dup = Paragraph("Alpha Band", ("Alpha Band is a rock band from Leeds.",))
    q2 = type(q)(q.qid, q.question, q.candidates + (dup,))
    r = retrieve(q2, _idf(q2), 2, 2)
    titles = [q2.candidates[i].title for i in r.initial + r.additional]
    assert titles.count("Alpha Band") == 1


def test_ties_broken_by_original_index():
    same = ("identical text here",)
    from ample.data import QuestionInput
    q = QuestionInput("t", "identical", tuple(Paragraph(f"T{i}", same) for i in range(4)))
    # titles differ so scores differ only via title tokens, which do not match the query
    r = rank(q, build_idf(list(q.candidates)))
    assert r.order == (0, 1, 2, 3)


def test_tokenize_drops_stopwords():
    assert tokenize("What is the Band of Leeds?") == ["band", "leeds"]
