"""Ollama chat client, output parsing, and the invalid-output taxonomy.

Statuses (predefined; see PROTOCOL.md §Invalid outputs):
  ok              parsed and valid
  parse_error     text returned but not valid JSON for the schema
  invalid_value   JSON parsed but a field is empty or out of range
  empty           no text returned
  length          generation stopped at the token limit (never retried)
  infra_error     connection failure, HTTP error, or timeout (retried, max 3 attempts)
"""

from __future__ import annotations

import json
import re
import time
import urllib.error
import urllib.request
from dataclasses import dataclass, field
from typing import Any, Protocol

RETRYABLE = {"infra_error"}
MAX_ATTEMPTS = 3


@dataclass
class CallResult:
    status: str
    parsed: dict | None
    raw_text: str
    meta: dict = field(default_factory=dict)
    attempts: list[dict] = field(default_factory=list)


class ChatBackend(Protocol):
    def chat(self, body: dict) -> dict: ...


class OllamaBackend:
    def __init__(self, host: str = "http://localhost:11434", timeout_s: float = 300.0):
        self.host = host.rstrip("/")
        self.timeout_s = timeout_s

    def chat(self, body: dict) -> dict:
        req = urllib.request.Request(
            self.host + "/api/chat",
            data=json.dumps(body).encode(),
            headers={"Content-Type": "application/json"},
        )
        with urllib.request.urlopen(req, timeout=self.timeout_s) as r:
            return json.load(r)

    def version(self) -> str:
        with urllib.request.urlopen(self.host + "/api/version", timeout=10) as r:
            return json.load(r)["version"]

    def show(self, model: str) -> dict:
        req = urllib.request.Request(
            self.host + "/api/show",
            data=json.dumps({"model": model}).encode(),
            headers={"Content-Type": "application/json"},
        )
        with urllib.request.urlopen(req, timeout=30) as r:
            return json.load(r)


def parse_answer(text: str) -> tuple[str, dict | None]:
    try:
        d = json.loads(text)
    except json.JSONDecodeError:
        return "parse_error", None
    if not isinstance(d, dict) or not isinstance(d.get("answer"), str):
        return "parse_error", None
    conf = d.get("confidence")
    if isinstance(conf, bool) or not isinstance(conf, (int, float)):
        return "parse_error", None
    if not d["answer"].strip() or not (0 <= conf <= 100):
        return "invalid_value", None
    return "ok", {"answer": d["answer"].strip(), "confidence": int(round(conf))}


def parse_sufficiency(text: str) -> tuple[str, dict | None]:
    try:
        d = json.loads(text)
    except json.JSONDecodeError:
        return "parse_error", None
    if not isinstance(d, dict):
        return "parse_error", None
    score, label = d.get("score"), d.get("label")
    if isinstance(score, bool) or not isinstance(score, int):
        return "parse_error", None
    if score not in (0, 1, 2, 3, 4) or label not in ("insufficient", "uncertain", "sufficient"):
        return "invalid_value", None
    return "ok", {
        "score": score,
        "label": label,
        "missing_information": str(d.get("missing_information", "")),
        "explanation": str(d.get("explanation", "")),
    }


PARSERS = {"answer": parse_answer, "sufficiency": parse_sufficiency}


def answer_span_logprob(text: str, logprobs: list[dict] | None) -> tuple[float | None, int]:
    """Sum of log-probabilities of the tokens that overlap the answer string value.

    Returns (sum_logprob, n_tokens). exp(sum) is the model's sequence
    probability for the answer text as sampled (secondary confidence signal,
    amendment A2). Returns (None, 0) if the span cannot be located.
    """
    if not logprobs:
        return None, 0
    toks = [t.get("token", "") for t in logprobs]
    if "".join(toks) != text:
        return None, 0
    m = re.search(r'"answer"\s*:\s*"', text)
    if not m:
        return None, 0
    start = m.end()
    end = start
    while end < len(text) and not (text[end] == '"' and text[end - 1] != "\\"):
        end += 1
    total, n, pos = 0.0, 0, 0
    for t, lp in zip(toks, logprobs):
        t_start, t_end = pos, pos + len(t)
        pos = t_end
        if t_end > start and t_start < end:
            total += lp["logprob"]
            n += 1
    return (total, n) if n else (None, 0)


def call_model(
    backend: ChatBackend,
    model: str,
    messages: list[dict],
    schema: dict,
    options: dict[str, Any],
    kind: str,
    think: bool = False,
    keep_alive: str = "30m",
    sleep=time.sleep,
    logprobs: bool = False,
) -> CallResult:
    body = {
        "model": model,
        "messages": messages,
        "stream": False,
        "think": think,
        "format": schema,
        "options": options,
        "keep_alive": keep_alive,
    }
    if logprobs and kind == "answer":
        body["logprobs"] = True
    attempts: list[dict] = []
    for attempt in range(1, MAX_ATTEMPTS + 1):
        t0 = time.time()
        try:
            resp = backend.chat(body)
        except (urllib.error.URLError, TimeoutError, ConnectionError, OSError) as e:
            attempts.append({"attempt": attempt, "status": "infra_error", "error": repr(e), "wall_s": time.time() - t0})
            if attempt < MAX_ATTEMPTS:
                sleep(5 * attempt)
                continue
            return CallResult("infra_error", None, "", {}, attempts)
        wall = time.time() - t0
        text = (resp.get("message") or {}).get("content") or ""
        meta = {
            "done_reason": resp.get("done_reason"),
            "prompt_tokens": resp.get("prompt_eval_count"),
            "gen_tokens": resp.get("eval_count"),
            "total_duration_s": (resp.get("total_duration") or 0) / 1e9,
            "load_duration_s": (resp.get("load_duration") or 0) / 1e9,
            "prompt_eval_duration_s": (resp.get("prompt_eval_duration") or 0) / 1e9,
            "eval_duration_s": (resp.get("eval_duration") or 0) / 1e9,
            "wall_s": wall,
            "thinking_chars": len((resp.get("message") or {}).get("thinking") or ""),
        }
        if body.get("logprobs"):
            lp, n_lp = answer_span_logprob(text, resp.get("logprobs"))
            meta["answer_logprob"] = lp
            meta["answer_logprob_tokens"] = n_lp
        if resp.get("done_reason") == "length":
            status, parsed = "length", None
        elif not text.strip():
            status, parsed = "empty", None
        else:
            status, parsed = PARSERS[kind](text)
        attempts.append({"attempt": attempt, "status": status, "wall_s": wall})
        return CallResult(status, parsed, text, meta, attempts)
    raise AssertionError("unreachable")
