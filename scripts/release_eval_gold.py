"""Materialize eval gold, only after the protocol freeze is committed.

    python scripts/release_eval_gold.py

Refuses unless data/frozen/PROTOCOL_FROZEN exists, is committed, the working
tree is clean, and every file hash recorded in the freeze still matches.
"""

from __future__ import annotations

import hashlib
import json
import subprocess
import sys
from pathlib import Path

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT / "src"))

from ample.data import load_parquet_rows, write_jsonl  # noqa: E402
from ample.gold import gold_to_json, split_row  # noqa: E402
import yaml  # noqa: E402


def git(*args: str) -> str:
    return subprocess.run(["git", *args], cwd=ROOT, capture_output=True, text=True, check=True).stdout


def main() -> None:
    frozen = ROOT / "data/frozen/PROTOCOL_FROZEN"
    if not frozen.exists():
        sys.exit("no PROTOCOL_FROZEN: refusing")
    if git("ls-files", "data/frozen/PROTOCOL_FROZEN").strip() == "":
        sys.exit("PROTOCOL_FROZEN is not committed: refusing")
    if git("status", "--porcelain").strip():
        sys.exit("working tree not clean: refusing")
    spec = json.loads(frozen.read_text())
    for path, h in spec["sha256"].items():
        actual = hashlib.sha256((ROOT / path).read_bytes()).hexdigest()
        if actual != h:
            sys.exit(f"hash mismatch since freeze: {path}")

    cfg = yaml.safe_load((ROOT / "configs/data.yaml").read_text())
    raw = ROOT / cfg["raw_path"]
    if hashlib.sha256(raw.read_bytes()).hexdigest() != cfg["raw_sha256"]:
        sys.exit("raw checksum mismatch")
    ids = json.loads((ROOT / "data/frozen/splits.json").read_text())["splits"]["eval"]
    golds = {g.qid: g for g in (split_row(r)[1] for r in load_parquet_rows(raw))}
    out = ROOT / "data/work/gold/eval.jsonl"
    write_jsonl(out, [gold_to_json(golds[i]) for i in ids])
    print(f"released {len(ids)} eval gold records at freeze commit {git('rev-parse', 'HEAD').strip()}")


if __name__ == "__main__":
    main()
