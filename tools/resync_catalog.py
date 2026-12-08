#!/usr/bin/env python3
"""Resync the Gravion model registry from the stored weight artifacts.

Retraining writes new weights, but the registry entry in
``data/models.json`` only changes when the training driver rewrites
it. A retrain run through a side driver — or a kill mid-run — can
leave weights and registry disagreeing on parameter counts, weight
hashes and the seed example/class counts quoted in the notes (8 Dec
2026 cycle, 04:46 run: four retrained specialists were stale in the
registry). This tool recomputes every bundled entry from its stored
weights artifact and seed file and rewrites ``models.json``, so the
registry, the specs and the artifacts can never disagree.

Run: .venv/bin/python tools/resync_catalog.py [--check]

``--check`` reports the drift and exits 1 without writing anything.
Parameter counts are computed from the stored weights only, never
claimed from anywhere else.

Author: Priyanshu Kumar Thakur
"""
from __future__ import annotations

import argparse
import importlib.util
import json
import sys
from pathlib import Path

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT / "src"))

from gravion_ai.core_model import _weights_sha256, count_parameters  # noqa: E402

DATA = ROOT / "src" / "gravion_ai" / "data"
CATALOG = DATA / "models.json"


def _load_train_specialists():
    """Reuse the seed-corpus names from the training driver."""
    spec = importlib.util.spec_from_file_location(
        "train_specialists", ROOT / "tools" / "train_specialists.py"
    )
    tool = importlib.util.module_from_spec(spec)
    spec.loader.exec_module(tool)
    return tool


def _seed_counts(seed_path: Path) -> tuple[int, int] | None:
    """(examples, answer classes) in a seed file, or None if absent."""
    if not seed_path.exists():
        return None
    examples = 0
    classes: set[str] = set()
    for line in seed_path.read_text(encoding="utf-8").splitlines():
        if not line.strip():
            continue
        row = json.loads(line)
        examples += 1
        classes.add(row["completion"])
    return examples, len(classes)


def _notes(model_id: str, name: str, params: int, examples: int,
           classes: int, media_notes: str) -> str:
    """The registry note, in the exact shape train_specialists writes."""
    return (
        f"Includes local sparse n-gram classifier weights "
        f"({params:,} parameters counted from stored "
        f"quantized weights) trained only from the bundled Gravion-owned "
        f"{name} seed corpus ({examples} examples, "
        f"{classes} answer classes), with deterministic fallback when no "
        f"confident trained match is available. It runs offline with no "
        f"network and no API key."
        + media_notes
    )


def resync_catalog(catalog_path: Path = CATALOG,
                   data_dir: Path = DATA, write: bool = True) -> list[dict[str, object]]:
    """Recompute every bundled registry entry from stored weights.

    Returns one change record per entry, each naming the model id,
    whether it changed, and the old/new parameter counts. With
    ``write=False`` nothing is written; the records report the drift.
    """
    tool = _load_train_specialists()
    catalog = json.loads(catalog_path.read_text(encoding="utf-8"))
    records: list[dict[str, object]] = []
    for entry in catalog["models"]:
        model_id = entry["id"]
        record: dict[str, object] = {"id": model_id, "changed": False}
        artifact_rel = entry.get("weights_artifact")
        if not artifact_rel:
            records.append(record)
            continue
        # weights_artifact is relative to src/gravion_ai/, the parent
        # of the data directory, as the smoke test resolves it.
        artifact = json.loads(
            (data_dir.parent / artifact_rel).read_text(encoding="utf-8")
        )
        params = count_parameters(artifact)
        digest = _weights_sha256(artifact)
        seed = _seed_counts(data_dir / f"{model_id}-seed.jsonl")
        record["old_parameter_count"] = entry.get("parameter_count")
        record["parameter_count"] = params
        if entry.get("parameter_count") != params:
            entry["parameter_count"] = params
            record["changed"] = True
        if entry.get("weights_sha256") != digest:
            entry["weights_sha256"] = digest
            record["changed"] = True
        if entry.get("weights_status") != "included":
            entry["weights_status"] = "included"
            record["changed"] = True
        if seed is not None and model_id in tool.MODEL_NAMES:
            # The core model has no specialist seed corpus, so its
            # notes stay as the core training wrote them.
            examples, classes = seed
            name = tool.MODEL_NAMES[model_id]
            notes = _notes(model_id, name, params, examples, classes,
                           tool.MEDIA_NOTES.get(model_id, ""))
            if entry.get("notes") != notes:
                entry["notes"] = notes
                record["changed"] = True
        records.append(record)
    if write:
        catalog_path.write_text(
            json.dumps(catalog, indent=4, sort_keys=True) + "\n", encoding="utf-8"
        )
    return records


def main(argv: list[str] | None = None) -> int:
    parser = argparse.ArgumentParser(
        description="Resync data/models.json from the stored weight artifacts."
    )
    parser.add_argument(
        "--check",
        action="store_true",
        help="report drift without writing the catalog",
    )
    args = parser.parse_args(argv)
    if args.check:
        records = resync_catalog(write=False)
        drifted = [r for r in records if r["changed"]]
        for record in drifted:
            print(
                f"{record['id']}: {record['old_parameter_count']} -> "
                f"{record['parameter_count']}"
            )
        print(f"{len(drifted)} entr{'y' if len(drifted) == 1 else 'ies'} drifted")
        return 1 if drifted else 0
    records = resync_catalog()
    changed = [r for r in records if r["changed"]]
    for record in changed:
        print(
            f"{record['id']}: {record['old_parameter_count']} -> "
            f"{record['parameter_count']}"
        )
    print(f"resynced {len(changed)} of {len(records)} entries")
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
