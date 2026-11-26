"""Resumable inference runner.

Per question, in this order:
  1. deterministic BM25 retrieval (no model call)
  2. initial answer + confidence           (step "initial")
  3. evidence-sufficiency assessment        (step "sufficiency")
  4. three interventions in a per-question rotated order:
       "fresh"      same prompt as initial, different seed
       "reconsider" initial passages + initial answer
       "retrieve"   initial + additional passages + initial answer
     Each intervention is built only from the initial state. No intervention
     sees another intervention's output.

Every call is appended to ``calls.jsonl`` as soon as it finishes. On restart,
completed calls whose prompt and configuration hashes match are reused.
"""

from __future__ import annotations

import hashlib
import itertools
import json
import os
import time
from dataclasses import dataclass
from pathlib import Path
from typing import Callable

from ample import prompts
from ample.data import QuestionInput
from ample.llm import CallResult, ChatBackend, call_model
from ample.retrieval import IdfTable, question_term_coverage, rank_margin, retrieve

INTERVENTIONS = ("fresh", "reconsider", "retrieve")
ORDERS = list(itertools.permutations(INTERVENTIONS))


def derive_seed(base: int, qid: str, tag: str) -> int:
    h = hashlib.sha256(f"{base}:{qid}:{tag}".encode()).hexdigest()
    return int(h[:8], 16) % (2**31 - 1)


def intervention_order(base: int, qid: str) -> tuple[str, ...]:
    return ORDERS[derive_seed(base, qid, "order") % len(ORDERS)]


def sha(obj) -> str:
    return hashlib.sha256(json.dumps(obj, sort_keys=True).encode()).hexdigest()[:16]


@dataclass
class RunConfig:
    model: str
    answer_options: dict
    sufficiency_options: dict
    seed_base: int
    k_initial: int = 2
    k_additional: int = 2
    think: bool = False
    additional_mode: str = "link_then_bm25"
    logprobs: bool = True

    @classmethod
    def from_dict(cls, d: dict) -> "RunConfig":
        return cls(**d)


class CallLog:
    """Append-only JSONL log of model calls. Later records supersede earlier ones."""

    FINAL = {"ok", "parse_error", "invalid_value", "empty", "length"}

    def __init__(self, path: Path):
        self.path = path
        self.records: dict[tuple[str, str], dict] = {}
        if path.exists():
            with path.open() as f:
                for line in f:
                    if line.strip():
                        r = json.loads(line)
                        self.records[(r["qid"], r["step"])] = r

    def get_reusable(self, qid: str, step: str, prompt_sha: str, config_sha: str) -> dict | None:
        r = self.records.get((qid, step))
        if r and r["status"] in self.FINAL and r["prompt_sha"] == prompt_sha and r["config_sha"] == config_sha:
            return r
        return None

    def append(self, rec: dict) -> None:
        self.path.parent.mkdir(parents=True, exist_ok=True)
        with self.path.open("a") as f:
            f.write(json.dumps(rec, ensure_ascii=False, sort_keys=True) + "\n")
            f.flush()
            os.fsync(f.fileno())
        self.records[(rec["qid"], rec["step"])] = rec


def retrieval_record(q: QuestionInput, idf: IdfTable, cfg: RunConfig) -> dict:
    r = retrieve(q, idf, cfg.k_initial, cfg.k_additional, cfg.additional_mode)
    _, trunc_init = prompts.format_passages(q, r.initial)
    _, trunc_all = prompts.format_passages(q, r.initial + r.additional)
    return {
        "qid": q.qid,
        "additional_mode": cfg.additional_mode,
        "initial": list(r.initial),
        "additional": list(r.additional),
        "initial_titles": [q.candidates[i].title for i in r.initial],
        "additional_titles": [q.candidates[i].title for i in r.additional],
        "ranking": list(r.ranking.order),
        "scores": [round(s, 6) for s in r.ranking.scores],
        "rank_margin": rank_margin(r.ranking, cfg.k_initial),
        "term_coverage_initial": question_term_coverage(q, r.initial),
        "truncated": trunc_init or trunc_all,
    }


def build_step(step: str, q: QuestionInput, ret: dict, initial_answer: str | None, cfg: RunConfig):
    """Return (messages, schema, kind, options, seed) for a step."""
    init_ids = tuple(ret["initial"])
    all_ids = init_ids + tuple(ret["additional"])
    if step == "initial":
        seed = derive_seed(cfg.seed_base, q.qid, "initial")
        return prompts.answer_messages(q, init_ids), prompts.ANSWER_SCHEMA, "answer", cfg.answer_options, seed
    if step == "sufficiency":
        seed = derive_seed(cfg.seed_base, q.qid, "sufficiency")
        return (
            prompts.sufficiency_messages(q, init_ids),
            prompts.SUFFICIENCY_SCHEMA,
            "sufficiency",
            cfg.sufficiency_options,
            seed,
        )
    # Interventions share one seed per question (common random numbers).
    seed = derive_seed(cfg.seed_base, q.qid, "intervention")
    assert initial_answer is not None
    if step == "fresh":
        msgs = prompts.answer_messages(q, init_ids)
    elif step == "reconsider":
        msgs = prompts.reconsider_messages(q, init_ids, initial_answer)
    elif step == "retrieve":
        msgs = prompts.reconsider_messages(q, all_ids, initial_answer)
    else:
        raise ValueError(step)
    return msgs, prompts.ANSWER_SCHEMA, "answer", cfg.answer_options, seed


def run_question(
    q: QuestionInput,
    idf: IdfTable,
    cfg: RunConfig,
    backend: ChatBackend,
    log: CallLog,
    caller: Callable[..., CallResult] = call_model,
) -> None:
    ret = retrieval_record(q, idf, cfg)
    config_sha = sha({"model": cfg.model, "think": cfg.think})

    def do(step: str, initial_answer: str | None, order_index: int):
        msgs, schema, kind, options, seed = build_step(step, q, ret, initial_answer, cfg)
        opts = dict(options, seed=seed)
        prompt_sha = sha({"messages": msgs, "schema": schema, "options": opts})
        cached = log.get_reusable(q.qid, step, prompt_sha, config_sha)
        if cached:
            return cached
        started = time.time()
        res = caller(backend, cfg.model, msgs, schema, opts, kind, think=cfg.think, logprobs=cfg.logprobs)
        rec = {
            "qid": q.qid,
            "step": step,
            "order_index": order_index,
            "status": res.status,
            "parsed": res.parsed,
            "raw_text": res.raw_text,
            "meta": res.meta,
            "attempts": res.attempts,
            "messages": msgs,
            "options": opts,
            "prompt_sha": prompt_sha,
            "config_sha": config_sha,
            "model": cfg.model,
            "started_at": started,
        }
        log.append(rec)
        return rec

    init = do("initial", None, 0)
    initial_answer = init["parsed"]["answer"] if init["status"] == "ok" else ""
    do("sufficiency", None, 1)
    for i, step in enumerate(intervention_order(cfg.seed_base, q.qid), start=2):
        do(step, initial_answer, i)
    return ret


def assemble_episode(qid: str, ret: dict, log: CallLog) -> dict:
    """Combine calls into one record per question, applying predefined fallbacks.

    * Invalid initial answer -> answer "" (scored incorrect), confidence None.
    * Invalid intervention   -> falls back to the initial answer, flagged.
    * Invalid sufficiency    -> score None (policies apply their own fallback).
    """
    rec = lambda step: log.records.get((qid, step))  # noqa: E731
    init = rec("initial")
    ep: dict = {"qid": qid, "retrieval": ret}
    ok = init is not None and init["status"] == "ok"
    ep["initial"] = {
        "answer": init["parsed"]["answer"] if ok else "",
        "confidence": init["parsed"]["confidence"] if ok else None,
        "answer_logprob": init["meta"].get("answer_logprob") if ok else None,
        "status": init["status"] if init else "missing",
    }
    suf = rec("sufficiency")
    suf_ok = suf is not None and suf["status"] == "ok"
    ep["sufficiency"] = {
        "score": suf["parsed"]["score"] if suf_ok else None,
        "label": suf["parsed"]["label"] if suf_ok else None,
        "missing_information": suf["parsed"]["missing_information"] if suf_ok else None,
        "explanation": suf["parsed"]["explanation"] if suf_ok else None,
        "status": suf["status"] if suf else "missing",
    }
    ep["interventions"] = {
        "retain": {"answer": ep["initial"]["answer"], "status": "ok", "fallback": False}
    }
    for step in INTERVENTIONS:
        r = rec(step)
        r_ok = r is not None and r["status"] == "ok"
        ep["interventions"][step] = {
            "answer": r["parsed"]["answer"] if r_ok else ep["initial"]["answer"],
            "confidence": r["parsed"]["confidence"] if r_ok else None,
            "status": r["status"] if r else "missing",
            "fallback": not r_ok,
        }
    ep["cost"] = {
        step: {
            k: (rec(step) or {}).get("meta", {}).get(k)
            for k in ("prompt_tokens", "gen_tokens", "wall_s", "done_reason")
        }
        for step in ("initial", "sufficiency", *INTERVENTIONS)
    }
    return ep
