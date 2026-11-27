"""Score the bundled local models over a set of requests.

Prints one JSON report per model. The rows come from a file the caller
chooses; no endpoint, model or vendor name is hard-coded here.
"""

from __future__ import annotations

import argparse
import json
import sys
from pathlib import Path

ROOT = Path(__file__).resolve().parent.parent
sys.path.insert(0, str(ROOT / "src"))

from gravion_ai.core_model import load_weights
from gravion_ai.training.evaluate import (
    load_rows,
    load_tagged_rows,
    score_rows,
)

DATA = ROOT / "src" / "gravion_ai" / "data"


def _weights_path(model_id: str, override: str | None) -> Path:
    if override:
        return Path(override)
    return DATA / f"{model_id}-weights.json"


def main(argv: list[str] | None = None) -> int:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument(
        "--model",
        action="append",
        default=[],
        help="model id to score; repeat for more than one",
    )
    parser.add_argument(
        "--all",
        action="store_true",
        help="score every model named in the rows file",
    )
    parser.add_argument("--rows", required=True, help="JSONL file of request/answer rows")
    parser.add_argument(
        "--weights",
        help="score this weights file instead of the bundled one",
    )
    args = parser.parse_args(argv)

    rows_path = Path(args.rows)
    if not rows_path.exists():
        parser.error(f"rows file not found: {rows_path}")

    grouped = load_tagged_rows(rows_path)
    model_ids = list(args.model)
    if args.all:
        model_ids += [name for name in grouped if name]
    if not model_ids:
        parser.error("pass --model or --all")

    for model_id in dict.fromkeys(model_ids):
        rows = grouped.get(model_id) or load_rows(rows_path)
        model = load_weights(_weights_path(model_id, args.weights), model_id=model_id)
        report = score_rows(model, rows)
        print(
            json.dumps(
                {"model": model_id, **report},
                sort_keys=True,
            )
        )
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
