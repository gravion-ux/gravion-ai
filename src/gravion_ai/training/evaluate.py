"""Measuring how well a local model answers a set of requests."""

from __future__ import annotations

import json
from pathlib import Path


def load_rows(path: Path | str) -> list[tuple[str, str]]:
    """Read a JSONL file of {"prompt", "completion"} rows."""
    rows: list[tuple[str, str]] = []
    for line in Path(path).read_text(encoding="utf-8").splitlines():
        if not line.strip():
            continue
        record = json.loads(line)
        rows.append((str(record["prompt"]), str(record["completion"])))
    return rows


def load_tagged_rows(path: Path | str) -> dict[str, list[tuple[str, str]]]:
    """Read a JSONL file whose rows may name the model they belong to.

    Rows without a model name are grouped under the empty key, so a
    plain request/answer file can still be read by this function.
    """
    grouped: dict[str, list[tuple[str, str]]] = {}
    for line in Path(path).read_text(encoding="utf-8").splitlines():
        if not line.strip():
            continue
        record = json.loads(line)
        model = str(record.get("model", ""))
        grouped.setdefault(model, []).append(
            (str(record["prompt"]), str(record["completion"]))
        )
    return grouped


def score_rows(model, rows: list[tuple[str, str]]) -> dict:
    """The exact-match score of a model over a set of requests.

    The answer must match exactly: a model that is nearly right is wrong
    here, because a user sees the whole sentence.
    """
    if not rows:
        return {"rows": 0, "correct": 0, "accuracy": 0.0}
    correct = sum(1 for prompt, answer in rows if model.predict(prompt) == answer)
    return {"rows": len(rows), "correct": correct, "accuracy": correct / len(rows)}


def accuracy(model, rows: list[tuple[str, str]]) -> float:
    """The exact-match accuracy of a model over a set of requests."""
    return float(score_rows(model, rows)["accuracy"])
