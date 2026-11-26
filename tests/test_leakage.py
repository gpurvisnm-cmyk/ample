"""Gold answers, supporting facts, and question types must be unreachable from inference."""

import ast
import dataclasses
from pathlib import Path

from ample.data import QuestionInput

SRC = Path(__file__).resolve().parents[1] / "src" / "ample"
SCRIPTS = Path(__file__).resolve().parents[1] / "scripts"
INFERENCE_MODULES = ["data.py", "retrieval.py", "prompts.py", "llm.py", "runner.py"]
FORBIDDEN_NAMES = {"gold", "GoldRecord", "gold_from_json", "supporting_facts", "answer_gold"}


def _imports(path):
    tree = ast.parse(path.read_text())
    mods = set()
    for node in ast.walk(tree):
        if isinstance(node, ast.Import):
            mods.update(a.name for a in node.names)
        elif isinstance(node, ast.ImportFrom):
            mods.add(node.module or "")
    return mods


def test_inference_view_has_no_gold_fields():
    fields = {f.name for f in dataclasses.fields(QuestionInput)}
    assert fields == {"qid", "question", "candidates"}


def test_inference_modules_do_not_import_gold_or_evaluation():
    for name in INFERENCE_MODULES:
        mods = _imports(SRC / name)
        assert "ample.gold" not in mods and "ample.evaluation" not in mods, name


def test_inference_modules_do_not_mention_gold_identifiers():
    for name in INFERENCE_MODULES:
        tree = ast.parse((SRC / name).read_text())
        idents = {n.id for n in ast.walk(tree) if isinstance(n, ast.Name)}
        idents |= {n.attr for n in ast.walk(tree) if isinstance(n, ast.Attribute)}
        assert not (idents & FORBIDDEN_NAMES), (name, idents & FORBIDDEN_NAMES)


def test_inference_script_reads_only_inputs():
    text = (SCRIPTS / "run_inference.py").read_text()
    mods = _imports(SCRIPTS / "run_inference.py")
    assert "ample.gold" not in mods and "ample.evaluation" not in mods
    assert "data/work/gold" not in text and '"gold"' not in text


def test_inference_files_contain_no_answer_keys():
    import json
    root = Path(__file__).resolve().parents[1] / "data/work/inputs"
    for f in root.glob("*.jsonl"):
        for line in f.read_text().splitlines():
            assert set(json.loads(line)) == {"qid", "question", "candidates"}


def test_eval_gold_not_materialized_before_freeze():
    root = Path(__file__).resolve().parents[1]
    frozen = (root / "data/frozen/PROTOCOL_FROZEN").exists()
    if not frozen:
        assert not (root / "data/work/gold/eval.jsonl").exists()
