import urllib.error

from ample.llm import call_model, parse_answer, parse_sufficiency
from ample.prompts import ANSWER_SCHEMA


def test_parse_answer_valid_and_invalid():
    assert parse_answer('{"answer": " Paris ", "confidence": 90}') == ("ok", {"answer": "Paris", "confidence": 90})
    assert parse_answer("not json")[0] == "parse_error"
    assert parse_answer('{"answer": "", "confidence": 50}')[0] == "invalid_value"
    assert parse_answer('{"answer": "x", "confidence": 150}')[0] == "invalid_value"
    assert parse_answer('{"answer": "x", "confidence": true}')[0] == "parse_error"
    assert parse_answer('{"answer": "x"}')[0] == "parse_error"


def test_parse_sufficiency():
    ok = '{"missing_information":"none","explanation":"P1","score":3,"label":"sufficient"}'
    assert parse_sufficiency(ok)[0] == "ok"
    assert parse_sufficiency(ok.replace("3", "7"))[0] == "invalid_value"
    assert parse_sufficiency(ok.replace('"sufficient"', '"maybe"'))[0] == "invalid_value"


class FakeBackend:
    def __init__(self, responses):
        self.responses = list(responses)
        self.calls = 0

    def chat(self, body):
        self.calls += 1
        r = self.responses.pop(0)
        if isinstance(r, Exception):
            raise r
        return r


def _resp(text, reason="stop"):
    return {"message": {"content": text}, "done_reason": reason, "prompt_eval_count": 10, "eval_count": 5}


def test_infra_errors_retried_then_recorded():
    b = FakeBackend([urllib.error.URLError("down"), _resp('{"answer":"a","confidence":5}')])
    res = call_model(b, "m", [], ANSWER_SCHEMA, {}, "answer", sleep=lambda s: None)
    assert res.status == "ok" and b.calls == 2 and res.attempts[0]["status"] == "infra_error"


def test_infra_errors_give_up_after_max():
    b = FakeBackend([urllib.error.URLError("down")] * 3)
    res = call_model(b, "m", [], ANSWER_SCHEMA, {}, "answer", sleep=lambda s: None)
    assert res.status == "infra_error" and len(res.attempts) == 3


def test_length_and_parse_failures_not_retried():
    for resp, status in [(_resp('{"answer": "a', "length"), "length"), (_resp("garbage"), "parse_error"), (_resp(""), "empty")]:
        b = FakeBackend([resp, _resp('{"answer":"a","confidence":5}')])
        res = call_model(b, "m", [], ANSWER_SCHEMA, {}, "answer", sleep=lambda s: None)
        assert res.status == status and b.calls == 1


def test_answer_span_logprob():
    from ample.llm import answer_span_logprob

    text = '{"answer": "New York", "confidence": 90}'
    toks = ['{"', 'answer', '":', ' "', 'New', ' York', '",', ' "', 'confidence', '":', ' ', '90', '}']
    assert "".join(toks) == text
    lps = [{"token": t, "logprob": -0.1 if t in ("New", " York") else -1.0} for t in toks]
    total, n = answer_span_logprob(text, lps)
    assert n == 2 and abs(total + 0.2) < 1e-9
    assert answer_span_logprob(text, None) == (None, 0)
