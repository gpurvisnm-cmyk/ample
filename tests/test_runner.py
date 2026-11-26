import json

from conftest import make_question

from ample.llm import CallResult
from ample.retrieval import build_idf
from ample.runner import INTERVENTIONS, CallLog, RunConfig, assemble_episode, intervention_order, run_question

CFG = RunConfig(model="m", answer_options={"temperature": 0.7}, sufficiency_options={"temperature": 0}, seed_base=1)


class RecordingCaller:
    """Fake model: answers are tagged with the step so leakage between steps is visible."""

    def __init__(self, fail_steps=()):
        self.prompts = []
        self.fail_steps = set(fail_steps)

    def __call__(self, backend, model, msgs, schema, opts, kind, think=False, logprobs=False):
        text = msgs[-1]["content"]
        self.prompts.append(text)
        step = self._step(text, kind)
        if step in self.fail_steps:
            return CallResult("parse_error", None, "junk", {"done_reason": "stop"}, [])
        if kind == "sufficiency":
            return CallResult("ok", {"score": 2, "label": "uncertain", "missing_information": "", "explanation": ""}, "{}", {}, [])
        return CallResult("ok", {"answer": f"ANS-{len(self.prompts)}", "confidence": 50}, "{}", {}, [])

    @staticmethod
    def _step(text, kind):
        if kind == "sufficiency":
            return "sufficiency"
        if "previous attempt" in text:
            return "retrieve" if "[P3]" in text else "reconsider"
        return "answer"


def _run(tmp_path, caller):
    q = make_question()
    idf = build_idf(list(q.candidates))
    log = CallLog(tmp_path / "calls.jsonl")
    ret = run_question(q, idf, CFG, None, log, caller=caller)
    return q, ret, log


def test_interventions_see_only_initial_state(tmp_path):
    caller = RecordingCaller()
    q, ret, log = _run(tmp_path, caller)
    initial_answer = log.records[(q.qid, "initial")]["parsed"]["answer"]
    for step in INTERVENTIONS:
        rec = log.records[(q.qid, step)]
        text = rec["messages"][-1]["content"]
        others = [log.records[(q.qid, s)]["parsed"]["answer"] for s in INTERVENTIONS if s != step]
        assert not any(o in text for o in others), step
        if step != "fresh":
            assert initial_answer in text
    assert log.records[(q.qid, "fresh")]["messages"] == log.records[(q.qid, "initial")]["messages"]


def test_sufficiency_never_sees_initial_answer(tmp_path):
    caller = RecordingCaller()
    q, ret, log = _run(tmp_path, caller)
    ans = log.records[(q.qid, "initial")]["parsed"]["answer"]
    assert ans not in log.records[(q.qid, "sufficiency")]["messages"][-1]["content"]


def test_resume_reuses_completed_calls(tmp_path):
    c1 = RecordingCaller()
    _run(tmp_path, c1)
    assert len(c1.prompts) == 5
    c2 = RecordingCaller()
    _run(tmp_path, c2)
    assert len(c2.prompts) == 0
    lines = (tmp_path / "calls.jsonl").read_text().splitlines()
    assert len(lines) == 5 and all(json.loads(l)["status"] == "ok" for l in lines)


def test_infra_errors_rerun_on_resume_but_failures_are_kept(tmp_path):
    class Infra(RecordingCaller):
        def __call__(self, *a, **k):
            self.prompts.append("x")
            return CallResult("infra_error", None, "", {}, [{"attempt": 1, "status": "infra_error"}])

    _run(tmp_path, Infra())
    c = RecordingCaller()
    _run(tmp_path, c)
    assert len(c.prompts) == 5
    lines = (tmp_path / "calls.jsonl").read_text().splitlines()
    assert len(lines) == 10  # failure history preserved


def test_intervention_failure_falls_back_to_initial(tmp_path):
    caller = RecordingCaller(fail_steps={"reconsider"})
    q, ret, log = _run(tmp_path, caller)
    ep = assemble_episode(q.qid, ret, log)
    rc = ep["interventions"]["reconsider"]
    assert rc["fallback"] and rc["status"] == "parse_error"
    assert rc["answer"] == ep["initial"]["answer"]


def test_missing_sufficiency_recorded_as_none(tmp_path):
    caller = RecordingCaller(fail_steps={"sufficiency"})
    q, ret, log = _run(tmp_path, caller)
    ep = assemble_episode(q.qid, ret, log)
    assert ep["sufficiency"]["score"] is None and ep["sufficiency"]["status"] == "parse_error"


def test_execution_order_rotates_across_questions():
    orders = {intervention_order(20261125, f"q{i}") for i in range(200)}
    assert len(orders) == 6
