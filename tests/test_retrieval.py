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


def test_link_following_prioritizes_mentioned_titles():
    q = make_question()
    idf = _idf(q)
    r_bm25 = retrieve(q, idf, 2, 2, "bm25")
    r_link = retrieve(q, idf, 2, 2, "link_then_bm25")
    assert r_bm25.initial == r_link.initial
    init_text = " ".join(" ".join(q.candidates[i].sentences) for i in r_link.initial).lower()
    first = q.candidates[r_link.additional[0]].title.lower()
    assert first in init_text or not any(
        q.candidates[i].title.lower() in init_text for i in range(len(q.candidates)) if i not in r_link.initial
    )
    assert not set(r_link.initial) & set(r_link.additional)


def test_title_variants_strip_disambiguator():
    from ample.retrieval import mentioned_in

    assert mentioned_in("Doctor Strange (2016 film)", "He directed Doctor Strange in 2016.")
    assert not mentioned_in("Leeds", "Leedsville is a town.")
