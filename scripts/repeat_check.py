"""Measure run-to-run nondeterminism: re-send each logged initial-answer request
with an identical body (same seed) and record whether the parsed answer changes.

    python scripts/repeat_check.py results/pilot
"""

from __future__ import annotations

import json
import sys
from pathlib import Path

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT / "src"))

from ample.data import read_jsonl  # noqa: E402
from ample.llm import OllamaBackend, call_model  # noqa: E402
from ample.prompts import ANSWER_SCHEMA  # noqa: E402


def main() -> None:
    out = ROOT / sys.argv[1]
    calls = {}
    for r in read_jsonl(out / "calls.jsonl"):
        calls[(r["qid"], r["step"])] = r
    backend = OllamaBackend()
    path = out / "repeat_initial.jsonl"
    done = {r["qid"] for r in read_jsonl(path)} if path.exists() else set()
    for (qid, step), r in calls.items():
        if step != "initial" or qid in done or r["status"] != "ok":
            continue
        res = call_model(backend, r["model"], r["messages"], ANSWER_SCHEMA, r["options"], "answer")
        a0 = r["parsed"]["answer"]
        a1 = res.parsed["answer"] if res.parsed else ""
        row = {
            "qid": qid,
            "answer_original": a0,
            "answer_repeat": a1,
            "answer_same": a0.strip().lower() == a1.strip().lower(),
            "raw_identical": res.raw_text == r["raw_text"],
            "status": res.status,
            "confidence_original": r["parsed"]["confidence"],
            "confidence_repeat": res.parsed["confidence"] if res.parsed else None,
        }
        with path.open("a") as f:
            f.write(json.dumps(row, ensure_ascii=False) + "\n")
        print(qid, row["answer_same"], row["raw_identical"])


if __name__ == "__main__":
    main()
