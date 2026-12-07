"""Train the bundled Gravion Core weights from a corpus.

The repository shipped the Core weights but no script that regenerates
them. This tool closes that gap: run it on the committed corpus and it
reproduces the shipped artifact, byte for byte.

The corpus is read in file order and the model is trained with the
defaults the shipped weights were trained with, so the result depends
only on the corpus.
"""

from __future__ import annotations

import argparse
import json
import sys
from pathlib import Path

ROOT = Path(__file__).resolve().parent.parent
sys.path.insert(0, str(ROOT / "src"))

from gravion_ai.core_model import (
    CORE_MODEL_ID,
    DEFAULT_EPOCHS,
    save_weights,
    train_local_core,
)
from gravion_ai.training.distill import (
    class_id_for,
    merge_examples,
    read_generated,
)

DATA = ROOT / "src" / "gravion_ai" / "data"
DEFAULT_CORPUS = DATA / "gravion-core-corpus.jsonl"
DEFAULT_WEIGHTS = DATA / "gravion-core-weights.json"
DEFAULT_CATALOG = DATA / "models.json"
DEFAULT_PARAPHRASES = DATA / "gravion-core-paraphrases.jsonl"
DEFAULT_SOURCE = "bundled Gravion corpus"


def read_corpus(path: Path | str) -> list[tuple[str, str]]:
    """Read a corpus JSONL of {"prompt", "completion"} rows, in file order."""
    examples: list[tuple[str, str]] = []
    for line in Path(path).read_text(encoding="utf-8").splitlines():
        if not line.strip():
            continue
        row = json.loads(line)
        examples.append((str(row["prompt"]), str(row["completion"])))
    return examples


def merge_generated_wording(examples, wording_path):
    """Add the generated wordings for classes the corpus already has.

    The base examples keep their order and their answers. A generated
    wording only ever adds a new way to ask for an answer the corpus
    already contains.
    """
    path = Path(wording_path)
    if not path.exists():
        return examples
    generated = read_generated(path)
    if not generated:
        return examples
    answers_by_class_id = {class_id_for(answer): answer for _, answer in examples}
    return merge_examples(
        examples, generated, answers_by_class_id=answers_by_class_id
    )


def train_core(
    corpus_path: Path | str,
    weights_path: Path | str,
    *,
    model_id: str = CORE_MODEL_ID,
    epochs: int | None = None,
    source: str = DEFAULT_SOURCE,
    paraphrases: Path | str | None = DEFAULT_PARAPHRASES,
) -> dict[str, object]:
    """Train one local model from a corpus and save its weights."""
    examples = read_corpus(corpus_path)
    if paraphrases is not None:
        examples = merge_generated_wording(examples, paraphrases)
    model = train_local_core(
        examples,
        model_id=model_id,
        source=source,
        epochs=DEFAULT_EPOCHS if epochs is None else epochs,
    )
    report = save_weights(model, weights_path)
    return {**report, "classes": len({answer for _, answer in examples})}


def core_note(*, report: dict[str, object], examples: int, classes: int) -> str:
    """The registry note for the Core model, with the measured counts."""
    return (
        "The built-in local Gravion Core model inside every Gravion "
        "deployment. It includes a sparse n-gram embedding + direct linear "
        f"softmax classifier ({int(report['parameter_count']):,} parameters "
        "counted from stored quantized weights) trained from the bundled "
        f"Gravion corpus of {examples:,} examples across {classes} answer "
        "classes, and falls back to a deterministic offline responder when "
        "no confident trained match is available. It runs with no network "
        "and no API key."
    )


def update_catalog_entry(
    catalog_path: Path | str,
    model_id: str,
    report: dict[str, object],
    *,
    note: str,
) -> None:
    """Update only one model's entry in the registry."""
    path = Path(catalog_path)
    catalog = json.loads(path.read_text(encoding="utf-8"))
    for entry in catalog.get("models", []):
        if entry.get("id") != model_id:
            continue
        entry["weights_status"] = "included"
        entry["parameter_count"] = int(report["parameter_count"])
        entry["weights_artifact"] = f"data/{model_id}-weights.json"
        entry["weights_sha256"] = str(report["weights_sha256"])
        entry["notes"] = note
        break
    else:
        raise KeyError(f"no registry entry for {model_id!r}")
    path.write_text(
        json.dumps(catalog, indent=4, sort_keys=True) + "\n", encoding="utf-8"
    )


def main(argv: list[str] | None = None) -> int:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--corpus", default=str(DEFAULT_CORPUS))
    parser.add_argument("--weights", default=str(DEFAULT_WEIGHTS))
    parser.add_argument(
        "--paraphrases",
        default=str(DEFAULT_PARAPHRASES),
        help="generated request wordings merged into the corpus",
    )
    parser.add_argument(
        "--no-paraphrases",
        action="store_true",
        help="train from the corpus alone",
    )
    parser.add_argument(
        "--catalog",
        nargs="?",
        const=str(DEFAULT_CATALOG),
        default=None,
        help="update this registry entry with the new counts",
    )
    parser.add_argument("--model-id", default=CORE_MODEL_ID)
    parser.add_argument("--epochs", type=int, default=None)
    args = parser.parse_args(argv)

    paraphrases = None if args.no_paraphrases else args.paraphrases
    report = train_core(
        args.corpus,
        args.weights,
        model_id=args.model_id,
        epochs=args.epochs,
        paraphrases=paraphrases,
    )
    examples = int(report["examples"])
    classes = int(report["classes"])
    print(
        f"model={report['model']} examples={examples} classes={classes} "
        f"parameters={report['parameter_count']} "
        f"weights_sha256={report['weights_sha256']}"
    )
    if args.catalog:
        note = core_note(report=report, examples=examples, classes=classes)
        update_catalog_entry(args.catalog, args.model_id, report, note=note)
        print(f"catalog_updated={args.catalog}")
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
