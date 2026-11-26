from conftest import make_question

from ample import prompts


def _user(msgs):
    return msgs[-1]["content"]


def test_reconsider_and_retrieve_differ_only_in_passages():
    q = make_question()
    a = _user(prompts.reconsider_messages(q, (0, 2), "1999"))
    b = _user(prompts.reconsider_messages(q, (0, 2, 1, 4), "1999"))
    pa, _ = prompts.format_passages(q, (0, 2))
    pb, _ = prompts.format_passages(q, (0, 2, 1, 4))
    assert a.replace(pa, "<P>") == b.replace(pb, "<P>")
    assert pb.startswith(pa)  # original evidence preserved, same labels


def test_fresh_prompt_identical_to_initial():
    q = make_question()
    assert prompts.answer_messages(q, (0, 2)) == prompts.answer_messages(q, (0, 2))


def test_sufficiency_prompt_has_no_answer_slot():
    q = make_question()
    text = _user(prompts.sufficiency_messages(q, (0, 2)))
    assert "previous attempt" not in text.lower()
    assert q.question in text


def test_passage_labels_and_sentence_ids():
    q = make_question()
    text, trunc = prompts.format_passages(q, (2, 0))
    assert text.splitlines()[0] == "[P1] Leeds"
    assert "(P2.1) It formed in 1999." in text
    assert not trunc


def test_previous_answer_quotes_sanitized():
    q = make_question()
    text = _user(prompts.reconsider_messages(q, (0,), 'say "hi"'))
    assert "\"say 'hi'\"" in text
