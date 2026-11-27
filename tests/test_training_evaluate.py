import importlib.util
import json
from pathlib import Path

import pytest

from gravion_ai.core_model import save_weights, train_local_core
from gravion_ai.training.evaluate import (
    accuracy,
    load_rows,
    load_tagged_rows,
    score_rows,
)

ROOT = Path(__file__).resolve().parent.parent


def _load_tool():
    spec = importlib.util.spec_from_file_location(
        "eval_local_models_tool", ROOT / "tools" / "eval_local_models.py"
    )
    module = importlib.util.module_from_spec(spec)
    spec.loader.exec_module(module)
    return module


class _StubModel:
    def __init__(self, answers):
        self.answers = answers

    def predict(self, prompt):
        return self.answers.get(prompt)


def test_score_rows_counts_exact_matches():
    model = _StubModel({"a": "Answer A.", "b": "Answer B."})
    rows = [("a", "Answer A."), ("b", "Wrong."), ("c", "Answer C.")]

    report = score_rows(model, rows)

    assert report["rows"] == 3
    assert report["correct"] == 1
    assert report["accuracy"] == 1 / 3
    assert accuracy(model, rows) == 1 / 3


def test_score_rows_of_nothing_is_zero():
    assert score_rows(_StubModel({}), []) == {"rows": 0, "correct": 0, "accuracy": 0.0}


def test_load_rows_reads_prompt_and_completion(tmp_path):
    path = tmp_path / "rows.jsonl"
    path.write_text(
        '{"prompt": "a", "completion": "Answer A."}\n\n{"prompt": "b", "completion": "Answer B."}\n',
        encoding="utf-8",
    )

    assert load_rows(path) == [("a", "Answer A."), ("b", "Answer B.")]


def test_load_tagged_rows_groups_by_model(tmp_path):
    path = tmp_path / "rows.jsonl"
    path.write_text(
        '{"model": "m-one", "prompt": "a", "completion": "Answer A."}\n'
        '{"model": "m-two", "prompt": "b", "completion": "Answer B."}\n'
        '{"model": "m-one", "prompt": "c", "completion": "Answer C."}\n',
        encoding="utf-8",
    )

    grouped = load_tagged_rows(path)

    assert grouped["m-one"] == [("a", "Answer A."), ("c", "Answer C.")]
    assert grouped["m-two"] == [("b", "Answer B.")]


def _write_weights(path):
    model = train_local_core(
        [("what is a", "Answer A."), ("what is b", "Answer B.")],
        model_id="gravion-core",
        source="test",
        epochs=4,
    )
    save_weights(model, path)


def test_eval_cli_scores_a_model_and_prints_json(tmp_path, capsys):
    tool = _load_tool()
    weights = tmp_path / "gravion-core-weights.json"
    _write_weights(weights)
    rows = tmp_path / "rows.jsonl"
    rows.write_text(
        '{"prompt": "what is a", "completion": "Answer A."}\n'
        '{"prompt": "what is b", "completion": "Answer B."}\n',
        encoding="utf-8",
    )

    code = tool.main(["--model", "gravion-core", "--rows", str(rows), "--weights", str(weights)])

    assert code == 0
    report = json.loads(capsys.readouterr().out.strip())
    assert report["model"] == "gravion-core"
    assert report["rows"] == 2
    assert report["correct"] == 2
    assert report["accuracy"] == 1.0


def test_eval_cli_scores_every_model_named_in_the_rows(tmp_path, capsys):
    tool = _load_tool()
    weights = tmp_path / "gravion-core-weights.json"
    _write_weights(weights)
    rows = tmp_path / "rows.jsonl"
    rows.write_text(
        '{"model": "gravion-core", "prompt": "what is a", "completion": "Answer A."}\n',
        encoding="utf-8",
    )

    code = tool.main(["--all", "--rows", str(rows), "--weights", str(weights)])

    assert code == 0
    reports = [
        json.loads(line) for line in capsys.readouterr().out.strip().splitlines() if line
    ]
    assert [r["model"] for r in reports] == ["gravion-core"]


def test_eval_cli_refuses_a_missing_rows_file(tmp_path):
    tool = _load_tool()

    with pytest.raises(SystemExit):
        tool.main(["--model", "gravion-core", "--rows", str(tmp_path / "nope.jsonl")])
