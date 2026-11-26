"""Run (or resume) inference for one split. Reads only the inference view.

    python scripts/run_inference.py configs/pilot.yaml
"""

from __future__ import annotations

import json
import platform
import subprocess
import sys
import time
from pathlib import Path

import yaml

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT / "src"))

from ample import prompts  # noqa: E402
from ample.data import load_inputs  # noqa: E402
from ample.llm import OllamaBackend  # noqa: E402
from ample.retrieval import IdfTable  # noqa: E402
from ample.runner import CallLog, RunConfig, assemble_episode, run_question  # noqa: E402


def sh(cmd: list[str]) -> str:
    try:
        return subprocess.run(cmd, capture_output=True, text=True, timeout=20).stdout.strip()
    except Exception as e:  # environment metadata only
        return f"unavailable: {e!r}"


def environment(backend: OllamaBackend, model: str) -> dict:
    show = backend.show(model)
    tags = json.loads(sh(["curl", "-s", "http://localhost:11434/api/tags"]) or "{}")
    digest = next((m.get("digest") for m in tags.get("models", []) if m.get("name") == model), None)
    return {
        "ollama_server_version": backend.version(),
        "model": model,
        "model_digest": digest,
        "model_details": show.get("details"),
        "model_context_length": next(
            (v for k, v in (show.get("model_info") or {}).items() if k.endswith("context_length")), None
        ),
        "model_default_parameters": show.get("parameters"),
        "os": platform.platform(),
        "macos": sh(["sw_vers", "-productVersion"]),
        "cpu": sh(["sysctl", "-n", "machdep.cpu.brand_string"]),
        "memory_bytes": int(sh(["sysctl", "-n", "hw.memsize"]) or 0),
        "python": sys.version,
        "git_commit": sh(["git", "-C", str(ROOT), "rev-parse", "HEAD"]),
        "git_dirty": bool(sh(["git", "-C", str(ROOT), "status", "--porcelain"])),
        "prompt_template_sha": prompts.template_hashes(),
    }


def main() -> None:
    run_cfg = yaml.safe_load(Path(sys.argv[1]).read_text())
    base = yaml.safe_load((ROOT / run_cfg["base"]).read_text())
    cfg = RunConfig.from_dict(base)
    split = run_cfg["split"]
    out = ROOT / run_cfg["out_dir"]
    out.mkdir(parents=True, exist_ok=True)

    questions = load_inputs(ROOT / "data/work/inputs" / f"{split}.jsonl")
    if "limit" in run_cfg:
        questions = questions[: run_cfg["limit"]]
    idf = IdfTable.load(ROOT / "data/work/idf.json")
    backend = OllamaBackend()
    log = CallLog(out / "calls.jsonl")

    env = environment(backend, cfg.model)
    meta_path = out / "run_meta.json"
    history = json.loads(meta_path.read_text())["sessions"] if meta_path.exists() else []
    history.append({"started_at": time.time(), "environment": env, "config": base, "run_config": run_cfg})
    meta_path.write_text(json.dumps({"sessions": history}, indent=2, sort_keys=True) + "\n")

    episodes = []
    t0 = time.time()
    for n, q in enumerate(questions, start=1):
        ret = run_question(q, idf, cfg, backend, log)
        episodes.append(assemble_episode(q.qid, ret, log))
        statuses = {s: log.records[(q.qid, s)]["status"] for s in ("initial", "sufficiency", "fresh", "reconsider", "retrieve")}
        bad = {k: v for k, v in statuses.items() if v != "ok"}
        print(f"[{n}/{len(questions)}] {q.qid} {time.time() - t0:7.1f}s {'OK' if not bad else bad}", flush=True)

    with (out / "episodes.jsonl").open("w") as f:
        for ep in episodes:
            f.write(json.dumps(ep, ensure_ascii=False, sort_keys=True) + "\n")
    print(f"done: {len(episodes)} episodes in {time.time() - t0:.1f}s -> {out}")


if __name__ == "__main__":
    main()
