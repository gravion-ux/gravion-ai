import importlib.util
import json
from pathlib import Path

ROOT = Path(__file__).resolve().parent.parent


def _load_tool():
    spec = importlib.util.spec_from_file_location(
        "train_core_tool", ROOT / "tools" / "train_core.py"
    )
    module = importlib.util.module_from_spec(spec)
    spec.loader.exec_module(module)
    return module


def test_train_core_writes_weights_and_updates_only_its_entry(tmp_path):
    tool = _load_tool()
    corpus = tmp_path / "corpus.jsonl"
    corpus.write_text(
        "".join(
            json.dumps({"prompt": p, "completion": c}) + "\n"
            for p, c in [
                ("what is gravion", "Gravion is a local AI platform."),
                ("tell me about gravion tiers", "Tiers are readiness levels."),
                ("how does gravion run", "It runs locally, offline."),
            ]
        ),
        encoding="utf-8",
    )
    weights = tmp_path / "gravion-core-weights.json"

    report = tool.train_core(corpus, weights, epochs=4, paraphrases=None)

    assert weights.exists()
    assert report["parameter_count"] > 0

    catalog = tmp_path / "models.json"
    catalog.write_text(
        json.dumps(
            {
                "models": [
                    {"id": "gravion-core", "parameter_count": 1, "weights_sha256": ""},
                    {"id": "gravion-chat", "parameter_count": 7, "weights_sha256": "keep"},
                ]
            }
        ),
        encoding="utf-8",
    )

    tool.update_catalog_entry(catalog, "gravion-core", report, note="retrained")

    entries = {e["id"]: e for e in json.loads(catalog.read_text(encoding="utf-8"))["models"]}
    assert entries["gravion-core"]["parameter_count"] == report["parameter_count"]
    assert entries["gravion-core"]["weights_sha256"] == report["weights_sha256"]
    assert entries["gravion-chat"]["weights_sha256"] == "keep"


def test_train_core_reads_the_corpus_in_file_order(tmp_path):
    tool = _load_tool()
    corpus = tmp_path / "corpus.jsonl"
    corpus.write_text(
        '{"prompt": "first", "completion": "First answer."}\n'
        "\n"
        '{"prompt": "second", "completion": "Second answer."}\n',
        encoding="utf-8",
    )

    report = tool.train_core(corpus, tmp_path / "w.json", epochs=4, paraphrases=None)

    assert report["examples"] == 2
    assert report["model"] == "gravion-core"


def test_train_core_merges_the_generated_wordings(tmp_path):
    tool = _load_tool()
    corpus = tmp_path / "corpus.jsonl"
    corpus.write_text(
        '{"prompt": "what is gravion", "completion": "Gravion is local."}\n',
        encoding="utf-8",
    )
    wordings = tmp_path / "w.jsonl"
    wordings.write_text(
        json.dumps(
            {
                "prompt": "tell me about gravion",
                "class_id": tool.class_id_for("Gravion is local."),
            }
        )
        + "\n",
        encoding="utf-8",
    )

    report = tool.train_core(
        corpus, tmp_path / "w.json", epochs=4, paraphrases=wordings
    )

    assert report["examples"] == 2


def test_train_core_ignores_a_wording_for_an_unknown_class(tmp_path):
    tool = _load_tool()
    corpus = tmp_path / "corpus.jsonl"
    corpus.write_text(
        '{"prompt": "what is gravion", "completion": "Gravion is local."}\n',
        encoding="utf-8",
    )
    wordings = tmp_path / "w.jsonl"
    wordings.write_text(
        '{"prompt": "tell me about something else", "class_id": "ffffffffffffffff"}\n',
        encoding="utf-8",
    )

    report = tool.train_core(
        corpus, tmp_path / "w.json", epochs=4, paraphrases=wordings
    )

    assert report["examples"] == 1


def test_train_core_main_updates_the_registry_entry(tmp_path):
    tool = _load_tool()
    corpus = tmp_path / "corpus.jsonl"
    corpus.write_text(
        '{"prompt": "what is gravion", "completion": "Gravion is local."}\n'
        '{"prompt": "how does gravion run", "completion": "It runs offline."}\n',
        encoding="utf-8",
    )
    weights = tmp_path / "weights.json"
    catalog = tmp_path / "models.json"
    catalog.write_text(
        json.dumps(
            {"models": [{"id": "gravion-core", "parameter_count": 1, "weights_sha256": ""}]}
        ),
        encoding="utf-8",
    )

    code = tool.main(
        [
            "--corpus",
            str(corpus),
            "--weights",
            str(weights),
            "--catalog",
            str(catalog),
            "--no-paraphrases",
            "--epochs",
            "4",
        ]
    )

    assert code == 0
    entry = json.loads(catalog.read_text(encoding="utf-8"))["models"][0]
    assert entry["weights_status"] == "included"
    assert entry["parameter_count"] > 0
    assert "2 answer classes" in entry["notes"]


def test_update_catalog_entry_refuses_an_unknown_model(tmp_path):
    tool = _load_tool()
    catalog = tmp_path / "models.json"
    catalog.write_text(json.dumps({"models": [{"id": "gravion-core"}]}), encoding="utf-8")

    try:
        tool.update_catalog_entry(catalog, "gravion-nope", {"parameter_count": 1}, note="x")
    except KeyError:
        return
    raise AssertionError("an unknown model id must be refused")


def test_core_note_reports_the_measured_counts():
    tool = _load_tool()

    note = tool.core_note(
        report={"parameter_count": 10586543},
        examples=5657,
        classes=779,
    )

    assert "10,586,543 parameters" in note
    assert "5,657 examples" in note
    assert "779 answer classes" in note
