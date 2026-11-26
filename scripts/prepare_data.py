"""Build frozen splits, the BM25 IDF table, and the separated input/gold files.

Outputs
  data/frozen/splits.json        question ids per split (committed)
  data/frozen/split_audit.json   type mix, near-duplicates, document overlap (committed)
  data/work/idf.json             BM25 background statistics (regenerable; sha recorded)
  data/work/inputs/<split>.jsonl inference view: question + candidates only
  data/work/gold/<split>.jsonl   evaluation view (pilot, dev only; eval gold is held back)
"""

from __future__ import annotations

import hashlib
import json
import sys
from collections import Counter
from itertools import combinations
from pathlib import Path

import yaml

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT / "src"))

from ample.data import input_to_json, load_parquet_rows, sample_splits, write_jsonl  # noqa: E402
from ample.gold import gold_to_json, split_row  # noqa: E402
from ample.retrieval import build_idf  # noqa: E402


def sha256(path: Path) -> str:
    return hashlib.sha256(path.read_bytes()).hexdigest()


def main() -> None:
    cfg = yaml.safe_load((ROOT / "configs/data.yaml").read_text())
    raw = ROOT / cfg["raw_path"]
    actual = sha256(raw)
    if actual != cfg["raw_sha256"]:
        sys.exit(f"raw file checksum mismatch: {actual}")

    rows = load_parquet_rows(raw)
    pairs = [split_row(r) for r in rows]
    inputs = [p[0] for p in pairs]
    golds = {p[1].qid: p[1] for p in pairs}
    by_id = {q.qid: q for q in inputs}
    assert len(by_id) == len(inputs), "duplicate ids in source"

    # Exact duplicate questions in the source pool (reported, and handled by the
    # near-duplicate rule during sampling because Jaccard = 1).
    q_counts = Counter(q.question.strip().lower() for q in inputs)
    exact_dups = sum(c - 1 for c in q_counts.values() if c > 1)

    idf = build_idf([p for q in inputs for p in q.candidates])
    work = ROOT / "data/work"
    work.mkdir(parents=True, exist_ok=True)
    (work / "idf.json").write_text(json.dumps(idf.to_json(), sort_keys=True))

    splits, meta = sample_splits(inputs, cfg["sizes"], cfg["split_seed"], cfg["near_dup_threshold"])

    for name, ids in splits.items():
        write_jsonl(work / "inputs" / f"{name}.jsonl", [input_to_json(by_id[i]) for i in ids])
        # Held-out gold is not materialized until the protocol is frozen
        # (scripts/release_eval_gold.py). Audit counts below use it in memory only.
        if name != "eval":
            write_jsonl(work / "gold" / f"{name}.jsonl", [gold_to_json(golds[i]) for i in ids])

    # ---- audit
    audit: dict = {
        "source_rows": len(rows),
        "source_exact_duplicate_questions": exact_dups,
        "skipped_near_duplicates": meta["skipped_near_duplicates"],
        "idf_sha256": sha256(work / "idf.json"),
        "idf_n_docs": idf.n_docs,
        "splits": {},
        "pairwise_overlap": {},
    }
    titles = {}
    for name, ids in splits.items():
        g = [golds[i] for i in ids]
        qs = [by_id[i] for i in ids]
        yesno = sum(x.answer.strip().lower() in ("yes", "no") for x in g)
        titles[name] = {p.title for q in qs for p in q.candidates}
        audit["splits"][name] = {
            "n": len(ids),
            "type": dict(Counter(x.qtype for x in g)),
            "level": dict(Counter(x.level for x in g)),
            "yes_no_answers": yesno,
            "unique_candidate_titles": len(titles[name]),
        }
    for a, b in combinations(splits, 2):
        shared_ids = set(splits[a]) & set(splits[b])
        shared_titles = titles[a] & titles[b]
        audit["pairwise_overlap"][f"{a}~{b}"] = {
            "shared_question_ids": len(shared_ids),
            "shared_candidate_titles": len(shared_titles),
            "frac_of_smaller": round(len(shared_titles) / min(len(titles[a]), len(titles[b])), 4),
        }
    pool = Counter(golds[q.qid].qtype for q in inputs)
    audit["source_type_mix"] = dict(pool)

    frozen = ROOT / "data/frozen"
    frozen.mkdir(parents=True, exist_ok=True)
    (frozen / "splits.json").write_text(
        json.dumps({"config": cfg, "splits": splits}, indent=2, sort_keys=True) + "\n"
    )
    (frozen / "split_audit.json").write_text(json.dumps(audit, indent=2, sort_keys=True) + "\n")
    print(json.dumps({k: v for k, v in audit.items() if k != "skipped_near_duplicates"}, indent=2))
    print("near-duplicates skipped:", len(meta["skipped_near_duplicates"]))


if __name__ == "__main__":
    main()
