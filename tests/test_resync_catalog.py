"""Tests for tools/resync_catalog.py — the registry resync from stored weights."""
from __future__ import annotations

import importlib.util
import json
import sys
from pathlib import Path

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT / "src"))
sys.path.insert(0, str(ROOT / "tools"))

from gravion_ai.core_model import (  # noqa: E402
    _weights_sha256,
    count_parameters,
    save_weights,
    train_local_core,
)

_SPEC = importlib.util.spec_from_file_location(
    "resync_catalog", ROOT / "tools" / "resync_catalog.py"
)
resync_catalog_module = importlib.util.module_from_spec(_SPEC)
_SPEC.loader.exec_module(resync_catalog_module)
resync_catalog = resync_catalog_module.resync_catalog


def _tiny_catalog(tmp_path: Path) -> tuple[Path, Path, dict]:
    """A one-entry catalog whose weights artifact and seed live in tmp."""
    data_dir = tmp_path / "data"
    data_dir.mkdir()
    model = train_local_core(
        [("hello", "Hi there."), ("save money", "Track every expense.")],
        model_id="gravion-chat",
        source="data/gravion-chat-seed.jsonl",
        epochs=2,
        negatives=0,
    )
    save_weights(model, data_dir / "gravion-chat-weights.json")
    (data_dir / "gravion-chat-seed.jsonl").write_text(
        '{"completion": "Hi there.", "prompt": "hello"}\n'
        '{"completion": "Track every expense.", "prompt": "save money"}\n',
        encoding="utf-8",
    )
    artifact = json.loads(
        (data_dir / "gravion-chat-weights.json").read_text(encoding="utf-8")
    )
    entry = {
        "capabilities": ["chat"],
        "id": "gravion-chat",
        "notes": "stale notes",
        "parameter_count": 0,
        "status": "available",
        "tiers": ["tier-2"],
        "weights_artifact": "data/gravion-chat-weights.json",
        "weights_sha256": "0" * 64,
        "weights_status": "missing",
    }
    catalog_path = data_dir / "models.json"
    catalog_path.write_text(
        json.dumps({"comment": "test", "models": [entry]}, indent=4, sort_keys=True)
        + "\n",
        encoding="utf-8",
    )
    return catalog_path, data_dir, artifact


def test_resync_corrects_counts_hash_notes_and_status(tmp_path):
    catalog_path, data_dir, artifact = _tiny_catalog(tmp_path)
    records = resync_catalog(catalog_path, data_dir)
    assert len(records) == 1
    assert records[0]["changed"] is True
    entry = json.loads(catalog_path.read_text(encoding="utf-8"))["models"][0]
    assert entry["parameter_count"] == count_parameters(artifact)
    assert entry["weights_sha256"] == _weights_sha256(artifact)
    assert entry["weights_status"] == "included"
    assert f"{count_parameters(artifact):,} parameters" in entry["notes"]
    assert "2 examples, 2 answer classes" in entry["notes"]


def test_resync_is_idempotent(tmp_path):
    catalog_path, data_dir, _ = _tiny_catalog(tmp_path)
    resync_catalog(catalog_path, data_dir)
    records = resync_catalog(catalog_path, data_dir)
    assert records[0]["changed"] is False


def test_resync_check_mode_writes_nothing(tmp_path):
    catalog_path, data_dir, _ = _tiny_catalog(tmp_path)
    before = catalog_path.read_text(encoding="utf-8")
    records = resync_catalog(catalog_path, data_dir, write=False)
    assert records[0]["changed"] is True
    assert catalog_path.read_text(encoding="utf-8") == before
