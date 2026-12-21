"""Tests for the local model store: status, registration and asking a slot."""

import json
import sys
from pathlib import Path

import pytest

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT / "src"))

from gravion_ai.errors import GravionError
from gravion_ai.local_models import (
    ask_slot,
    register_slot_in_store,
    slot_status,
)

WEIGHT_BYTES = b"weight-bytes"


def _weights(folder: Path, name: str = "model.gguf") -> Path:
    folder.mkdir(parents=True, exist_ok=True)
    (folder / name).write_bytes(WEIGHT_BYTES)
    return folder


def test_an_empty_store_reports_no_slots(tmp_path):
    status = slot_status(store=tmp_path)

    assert status["count"] == 0
    assert status["slots"] == []


def test_registering_a_slot_writes_a_manifest(tmp_path):
    store = tmp_path / "store"
    weights = _weights(store / "primary")

    report = register_slot_in_store(
        weights,
        slot="primary",
        parameter_count=30_000_000_000,
        quantization="Q4_K_M",
        context_length=8192,
        attribution="NOTICE.txt",
    )

    assert report["slot"] == "primary"
    assert report["parameter_count"] == 30_000_000_000
    manifest = json.loads((weights / "manifest.json").read_text(encoding="utf-8"))
    assert manifest["files"][0]["bytes"] == len(WEIGHT_BYTES)


def test_the_status_reports_the_slot_and_its_verdict(tmp_path):
    store = tmp_path / "store"
    weights = _weights(store / "primary")
    register_slot_in_store(weights, slot="primary", parameter_count=30_000_000_000)

    status = slot_status(store=store)

    assert status["count"] == 1
    entry = status["slots"][0]
    assert entry["slot"] == "primary"
    assert entry["parameter_count"] == 30_000_000_000
    assert entry["verification"] == "verified"
    assert entry["capacity_verdict"]


def test_an_unknown_slot_is_refused(tmp_path):
    with pytest.raises(GravionError) as caught:
        slot_status(store=tmp_path, slot="missing")

    assert "missing" in str(caught.value)


def test_asking_a_missing_slot_is_refused(tmp_path):
    with pytest.raises(GravionError) as caught:
        ask_slot("hello", slot="missing", store=tmp_path)

    assert "missing" in str(caught.value)


def test_asking_a_slot_returns_the_answer_and_the_measurements(tmp_path, monkeypatch):
    store = tmp_path / "store"
    weights = _weights(store / "primary")
    register_slot_in_store(weights, slot="primary")

    class _Client:
        def chat(self, messages, **_options):
            prompt = messages[0]["content"]
            return {
                "content": f"answer to {prompt}",
                "usage": {"completion_tokens": 5},
                "raw": {},
            }

        def complete(self, prompt):
            return f"answer to {prompt}"

    class _Server:
        def __init__(self, slot, **_kwargs):
            self.slot = slot

        def client(self, model=None):
            return _Client()

        def running(self):
            class _Ctx:
                def __enter__(self_inner):
                    return self

                def __exit__(self_inner, *args):
                    return False

            return _Ctx()

    monkeypatch.setattr("gravion_ai.local_models.ModelServer", _Server)

    answer = ask_slot("what is gravion", slot="primary", store=store)

    assert answer["content"] == "answer to what is gravion"
    assert answer["slot"] == "primary"
    assert answer["latency_seconds"] >= 0
    assert answer["metrics"]["requests"] == 1


def test_an_unreachable_model_is_reported(tmp_path, monkeypatch):
    store = tmp_path / "store"
    weights = _weights(store / "primary")
    register_slot_in_store(weights, slot="primary")

    class _Server:
        def __init__(self, slot, **_kwargs):
            self.slot = slot

        def running(self):
            raise RuntimeError("the server command could not be started")

    monkeypatch.setattr("gravion_ai.local_models.ModelServer", _Server)

    with pytest.raises(GravionError) as caught:
        ask_slot("hello", slot="primary", store=store)

    assert "could not be reached" in str(caught.value)


def test_the_status_never_contains_a_credential(tmp_path):
    store = tmp_path / "store"
    weights = _weights(store / "primary")
    register_slot_in_store(weights, slot="primary")

    report = json.dumps(slot_status(store=store))

    assert "api_key" not in report
    assert "Bearer" not in report


def test_the_store_command_lists_the_installed_slots(tmp_path, capsys):
    from gravion_ai.cli import main

    store = tmp_path / "store"
    weights = _weights(store / "primary")
    register_slot_in_store(weights, slot="primary", parameter_count=30_000_000_000)

    code = main(["store", "list", "--store", str(store)])

    assert code == 0
    payload = json.loads(capsys.readouterr().out)
    assert payload["slots"][0]["slot"] == "primary"
    assert payload["slots"][0]["parameter_count"] == 30_000_000_000


def test_the_store_command_reports_an_unknown_slot(tmp_path, capsys):
    from gravion_ai.cli import main

    code = main(["store", "ask", "--slot", "missing", "--store", str(tmp_path), "hello"])

    assert code == 1
    assert "missing" in capsys.readouterr().err
