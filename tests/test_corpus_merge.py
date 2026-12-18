import importlib.util
import json
import re
from pathlib import Path

import pytest

ROOT = Path(__file__).resolve().parent.parent

# The markers a provider name would travel with: an address, an environment
# lookup or a credential. The check is structural on purpose — a list of
# provider names inside this test would put those names into the repository,
# which is the very thing the check exists to prevent.
PROVIDER_MARKERS = (
    "http://",
    "https://",
    "os.environ",
    "getenv",
)
# A credential is recognised by its shape — a long literal assigned to a
# credential name — not by the word alone, because the corpus answers talk
# about keys and tokens in plain English.
CREDENTIAL_PATTERN = re.compile(
    r"(?i)\b(?:api[-_ ]?key|access[-_ ]?token|secret|bearer)\b\s*[:=]\s*['\"][^'\"]{12,}"
)
ADDRESS_PATTERN = re.compile(r"[a-z0-9][a-z0-9-]{2,}\.(com|ai|net|org|io|dev|co)\b")
TOOL_NAMES = (
    "build_core_corpus",
    "train_specialists",
    "train_core",
    "generate_paraphrases",
    "eval_local_models",
)


def _load(name):
    spec = importlib.util.spec_from_file_location(name, ROOT / "tools" / f"{name}.py")
    module = importlib.util.module_from_spec(spec)
    spec.loader.exec_module(module)
    return module


def test_core_merge_adds_wording_with_the_class_answer(tmp_path):
    tool = _load("build_core_corpus")
    corpus = [{"prompt": "what is gravion", "completion": "Gravion is local."}]
    wording_file = tmp_path / "w.jsonl"
    wording_file.write_text(
        json.dumps(
            {
                "prompt": "tell me about gravion",
                "class_id": tool.class_id_for("Gravion is local."),
                "source": "generated",
                "source_id": "abcd1234",
            }
        )
        + "\n",
        encoding="utf-8",
    )

    merged = tool.merge_generated_wording(corpus, wording_file)

    assert merged[0] == corpus[0]
    assert {"prompt": "tell me about gravion", "completion": "Gravion is local."} in merged


def test_core_merge_ignores_a_wording_for_an_unknown_class(tmp_path):
    tool = _load("build_core_corpus")
    corpus = [{"prompt": "what is gravion", "completion": "Gravion is local."}]
    wording_file = tmp_path / "w.jsonl"
    wording_file.write_text(
        json.dumps({"prompt": "tell me about z", "class_id": "ffffffffffffffff"}) + "\n",
        encoding="utf-8",
    )

    assert tool.merge_generated_wording(corpus, wording_file) == corpus


def test_core_merge_without_a_wording_file_changes_nothing(tmp_path):
    tool = _load("build_core_corpus")
    corpus = [{"prompt": "what is gravion", "completion": "Gravion is local."}]

    assert tool.merge_generated_wording(corpus, tmp_path / "absent.jsonl") == corpus


def test_specialist_merge_adds_wording_with_the_class_answer(tmp_path):
    tool = _load("train_specialists")
    examples = [("please write a function", "Define a small function.")]
    wording_file = tmp_path / "w.jsonl"
    wording_file.write_text(
        json.dumps(
            {
                "prompt": "write me a function",
                "class_id": tool.class_id_for("Define a small function."),
                "source": "generated",
                "source_id": "abcd1234",
            }
        )
        + "\n",
        encoding="utf-8",
    )

    merged = tool.merge_generated_wording(examples, wording_file)

    assert merged[0] == examples[0]
    assert ("write me a function", "Define a small function.") in merged


def test_specialist_merge_without_a_wording_file_changes_nothing(tmp_path):
    tool = _load("train_specialists")
    examples = [("please write a function", "Define a small function.")]

    assert tool.merge_generated_wording(examples, tmp_path / "absent.jsonl") == examples


def test_the_held_out_set_is_not_rewritten(tmp_path):
    tool = _load("build_core_corpus")
    eval_path = tmp_path / "core-eval.jsonl"
    eval_path.write_text('{"prompt": "kept", "completion": "Kept."}\n', encoding="utf-8")

    written = tool.write_eval_file(
        [{"prompt": "new", "completion": "New."}], path=eval_path
    )

    assert written is False
    assert eval_path.read_text(encoding="utf-8") == '{"prompt": "kept", "completion": "Kept."}\n'


def test_the_held_out_set_is_written_when_asked(tmp_path):
    tool = _load("build_core_corpus")
    eval_path = tmp_path / "core-eval.jsonl"
    eval_path.write_text('{"prompt": "kept", "completion": "Kept."}\n', encoding="utf-8")

    written = tool.write_eval_file(
        [{"prompt": "new", "completion": "New."}], path=eval_path, force=True
    )

    assert written is True
    assert eval_path.read_text(encoding="utf-8") == '{"prompt": "new", "completion": "New."}\n'


def test_a_missing_held_out_set_is_created(tmp_path):
    tool = _load("build_core_corpus")
    eval_path = tmp_path / "core-eval.jsonl"

    written = tool.write_eval_file([{"prompt": "new", "completion": "New."}], path=eval_path)

    assert written is True
    assert eval_path.exists()


def test_the_tools_name_no_provider():
    for name in TOOL_NAMES:
        source = (ROOT / "tools" / f"{name}.py").read_text(encoding="utf-8").lower()
        for marker in PROVIDER_MARKERS:
            assert marker not in source, f"{name}.py contains {marker}"
        assert not CREDENTIAL_PATTERN.search(source), f"{name}.py holds a credential"
        assert not ADDRESS_PATTERN.search(source), f"{name}.py names an address"


def test_the_tools_write_no_provider_field():
    # A generated row carries a class id and a source digest, and nothing
    # that says which generator produced it.
    for name in ("build_core_corpus", "train_specialists"):
        source = (ROOT / "tools" / f"{name}.py").read_text(encoding="utf-8").lower()
        for field in ('"provider"', "'provider'", '"endpoint"', "'endpoint'", '"model"', "'model'"):
            assert field not in source, f"{name}.py writes a {field} field"


@pytest.mark.parametrize("name", ["build_core_corpus", "train_specialists"])
def test_the_tools_expose_the_class_id_helper(name):
    tool = _load(name)
    assert len(tool.class_id_for("An answer.")) == 16
