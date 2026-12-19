import importlib.util
import json
from pathlib import Path

import pytest

ROOT = Path(__file__).resolve().parent.parent


def _load_tool():
    spec = importlib.util.spec_from_file_location(
        "generate_paraphrases_tool", ROOT / "tools" / "generate_paraphrases.py"
    )
    module = importlib.util.module_from_spec(spec)
    spec.loader.exec_module(module)
    return module


class _FakeResponse:
    def __init__(self, payload):
        self._body = json.dumps(payload).encode("utf-8")

    def read(self):
        return self._body

    def __enter__(self):
        return self

    def __exit__(self, *_exc):
        return False


def _endpoint_file(tmp_path):
    path = tmp_path / "endpoints.json"
    path.write_text(
        json.dumps(
            {
                "endpoints": [
                    {
                        "base_url": "https://one.example/v1",
                        "api_key_env": "KEY_ONE",
                        "models": ["m-a"],
                        "role": "train",
                    },
                    {
                        "base_url": "https://two.example/v1",
                        "api_key_env": "KEY_TWO",
                        "models": ["m-b"],
                        "role": "eval",
                    },
                ]
            }
        ),
        encoding="utf-8",
    )
    return path


def _train_only_endpoint_file(tmp_path):
    path = tmp_path / "train-only.json"
    path.write_text(
        json.dumps(
            {
                "endpoints": [
                    {
                        "base_url": "https://one.example/v1",
                        "api_key_env": "KEY_ONE",
                        "models": ["m-a"],
                        "role": "train",
                    }
                ]
            }
        ),
        encoding="utf-8",
    )
    return path


def _two_train_endpoint_file(tmp_path):
    path = tmp_path / "two-train.json"
    path.write_text(
        json.dumps(
            {
                "endpoints": [
                    {
                        "base_url": "https://one.example/v1",
                        "api_key_env": "KEY_ONE",
                        "models": ["m-a"],
                        "role": "train",
                    },
                    {
                        "base_url": "https://three.example/v1",
                        "api_key_env": "KEY_THREE",
                        "models": ["m-b"],
                        "role": "train",
                    },
                ]
            }
        ),
        encoding="utf-8",
    )
    return path


def _corpus(tmp_path):
    path = tmp_path / "corpus.jsonl"
    path.write_text(
        '{"prompt": "what is gravion", "completion": "Gravion is local."}\n'
        '{"prompt": "explain gravion", "completion": "Gravion is local."}\n'
        '{"prompt": "what is tiers", "completion": "Tiers are levels."}\n',
        encoding="utf-8",
    )
    return path


def _answer_of(request):
    """The answer the request asks about, as the generator sees it."""
    payload = json.loads(request.data.decode("utf-8"))
    prompt = payload["messages"][0]["content"]
    return prompt.split("Reference answer: ", 1)[1].split("\n", 1)[0]


def _responder(wordings_by_answer):
    """A fake endpoint that answers with wordings chosen for the class asked about."""
    calls = []

    def fake_urlopen(request, timeout=None):
        calls.append(request.full_url)
        answer = _answer_of(request)
        wordings = wordings_by_answer.get(answer, ["a generic fresh request"])
        return _FakeResponse(
            {"choices": [{"message": {"content": json.dumps({"wordings": wordings})}}]}
        )

    return fake_urlopen, calls


def test_load_classes_returns_the_distinct_classes(tmp_path):
    tool = _load_tool()

    classes = tool.load_classes(_corpus(tmp_path))

    assert len(classes) == 2
    assert sorted(answer for _, answer in classes) == [
        "Gravion is local.",
        "Tiers are levels.",
    ]


def test_load_base_prompts_normalizes(tmp_path):
    tool = _load_tool()

    prompts = tool.load_base_prompts(_corpus(tmp_path))

    assert prompts == {"what is gravion", "explain gravion", "what is tiers"}


def test_load_heldout_groups_by_class(tmp_path):
    tool = _load_tool()
    heldout = tmp_path / "heldout.jsonl"
    heldout.write_text(
        '{"prompt": "How does Gravion work?", "completion": "Gravion is local."}\n',
        encoding="utf-8",
    )

    every, by_class = tool.load_heldout(heldout)

    assert every == {"how does gravion work"}
    assert by_class[tool.class_id_for("Gravion is local.")] == {"how does gravion work"}


def test_generate_writes_the_accepted_wordings(tmp_path, monkeypatch):
    tool = _load_tool()
    monkeypatch.setenv("KEY_ONE", "secret-value")
    fake, _calls = _responder(
        {
            "Gravion is local.": ["tell me about gravion", "gravion explained please"],
            "Tiers are levels.": ["what are the tiers", "describe the tier levels"],
        }
    )
    monkeypatch.setattr("gravion_ai.training.generate.urllib.request.urlopen", fake)
    out = tmp_path / "out.jsonl"

    report = tool.generate(
        endpoints=tool.load_endpoints(_endpoint_file(tmp_path)),
        corpus_path=_corpus(tmp_path),
        out_path=out,
        role="train",
        per_class=2,
        workers=1,
    )

    rows = tool.read_generated(out)
    assert report["generated"] == 4
    assert {row.class_id for row in rows} == {
        tool.class_id_for("Gravion is local."),
        tool.class_id_for("Tiers are levels."),
    }
    assert all(row.source == "generated" for row in rows)
    assert all(row.source_id for row in rows)


def test_generate_refuses_a_wording_that_matches_a_held_out_request(tmp_path, monkeypatch):
    tool = _load_tool()
    monkeypatch.setenv("KEY_ONE", "secret-value")
    fake, _calls = _responder(
        {
            "Gravion is local.": ["how does gravion work", "tell me about gravion"],
            "Tiers are levels.": ["what are the tiers", "describe the tier levels"],
        }
    )
    monkeypatch.setattr("gravion_ai.training.generate.urllib.request.urlopen", fake)
    heldout = tmp_path / "heldout.jsonl"
    heldout.write_text(
        '{"prompt": "how does gravion work", "completion": "Gravion is local."}\n',
        encoding="utf-8",
    )
    out = tmp_path / "out.jsonl"

    tool.generate(
        endpoints=tool.load_endpoints(_endpoint_file(tmp_path)),
        corpus_path=_corpus(tmp_path),
        out_path=out,
        role="train",
        per_class=2,
        heldout_path=heldout,
        workers=1,
    )

    prompts = {row.prompt for row in tool.read_generated(out)}
    assert "how does gravion work" not in prompts


def test_generate_drops_a_wording_that_already_belongs_to_another_class(tmp_path, monkeypatch):
    tool = _load_tool()
    monkeypatch.setenv("KEY_ONE", "secret-value")
    fake, _calls = _responder(
        {
            "Gravion is local.": ["tell me about the tiers", "describe the tier levels"],
            "Tiers are levels.": ["tell me about the tiers", "what are the tiers"],
        }
    )
    monkeypatch.setattr("gravion_ai.training.generate.urllib.request.urlopen", fake)
    out = tmp_path / "out.jsonl"

    tool.generate(
        endpoints=tool.load_endpoints(_endpoint_file(tmp_path)),
        corpus_path=_corpus(tmp_path),
        out_path=out,
        role="train",
        per_class=2,
        workers=1,
    )

    prompts = [row.prompt for row in tool.read_generated(out)]
    assert prompts.count("tell me about the tiers") == 1


def test_generate_resumes_and_does_not_repeat_a_class(tmp_path, monkeypatch):
    tool = _load_tool()
    monkeypatch.setenv("KEY_ONE", "secret-value")
    fake, calls = _responder(
        {
            "Gravion is local.": ["tell me about gravion"],
            "Tiers are levels.": ["what are the tiers"],
        }
    )
    monkeypatch.setattr("gravion_ai.training.generate.urllib.request.urlopen", fake)
    out = tmp_path / "out.jsonl"

    tool.generate(
        endpoints=tool.load_endpoints(_endpoint_file(tmp_path)),
        corpus_path=_corpus(tmp_path),
        out_path=out,
        role="train",
        per_class=1,
        workers=1,
    )
    first = len(calls)

    report = tool.generate(
        endpoints=tool.load_endpoints(_endpoint_file(tmp_path)),
        corpus_path=_corpus(tmp_path),
        out_path=out,
        role="train",
        per_class=1,
        workers=1,
    )

    assert report["generated"] == 0
    assert len(calls) == first


def test_generate_writes_evaluation_rows_with_the_model_name(tmp_path, monkeypatch):
    tool = _load_tool()
    monkeypatch.setenv("KEY_TWO", "secret-value")
    fake, _calls = _responder(
        {
            "Gravion is local.": ["a cross request about gravion"],
            "Tiers are levels.": ["a cross request about tiers"],
        }
    )
    monkeypatch.setattr("gravion_ai.training.generate.urllib.request.urlopen", fake)
    out = tmp_path / "eval.jsonl"

    tool.generate(
        endpoints=tool.load_endpoints(_endpoint_file(tmp_path)),
        corpus_path=_corpus(tmp_path),
        out_path=out,
        role="eval",
        per_class=1,
        model_tag="gravion-core",
        workers=1,
    )

    rows = [json.loads(line) for line in out.read_text(encoding="utf-8").splitlines() if line]
    assert rows
    assert {row["model"] for row in rows} == {"gravion-core"}
    assert all(row["completion"] for row in rows)


def test_generate_resumes_the_evaluation_file_without_repeating_a_class(tmp_path, monkeypatch):
    tool = _load_tool()
    monkeypatch.setenv("KEY_TWO", "secret-value")
    fake, calls = _responder(
        {
            "Gravion is local.": ["a cross request about gravion"],
            "Tiers are levels.": ["a cross request about tiers"],
        }
    )
    monkeypatch.setattr("gravion_ai.training.generate.urllib.request.urlopen", fake)
    out = tmp_path / "eval.jsonl"

    tool.generate(
        endpoints=tool.load_endpoints(_endpoint_file(tmp_path)),
        corpus_path=_corpus(tmp_path),
        out_path=out,
        role="eval",
        per_class=1,
        model_tag="gravion-core",
        workers=1,
    )
    first = len(calls)

    report = tool.generate(
        endpoints=tool.load_endpoints(_endpoint_file(tmp_path)),
        corpus_path=_corpus(tmp_path),
        out_path=out,
        role="eval",
        per_class=1,
        model_tag="gravion-core",
        workers=1,
    )

    assert report["generated"] == 0
    assert len(calls) == first


def test_each_generator_contributes_its_share_of_the_wordings(tmp_path, monkeypatch):
    tool = _load_tool()
    monkeypatch.setenv("KEY_ONE", "secret-value")
    monkeypatch.setenv("KEY_THREE", "secret-value")
    calls = []

    def fake_urlopen(request, timeout=None):
        calls.append(request.full_url)
        if "one.example" in request.full_url:
            wordings = ["tell me about gravion", "gravion explained please"]
        else:
            wordings = ["describe gravion briefly", "gravion in plain words"]
        if _answer_of(request) == "Tiers are levels.":
            wordings = [wording.replace("gravion", "tiers") for wording in wordings]
        return _FakeResponse(
            {"choices": [{"message": {"content": json.dumps({"wordings": wordings})}}]}
        )

    monkeypatch.setattr("gravion_ai.training.generate.urllib.request.urlopen", fake_urlopen)
    out = tmp_path / "out.jsonl"

    tool.generate(
        endpoints=tool.load_endpoints(_two_train_endpoint_file(tmp_path)),
        corpus_path=_corpus(tmp_path),
        out_path=out,
        role="train",
        per_class=4,
        workers=1,
    )

    rows = tool.read_generated(out)
    assert len(rows) == 8
    assert len({row.source_id for row in rows}) == 2
    assert len([call for call in calls if "one.example" in call]) == 2
    assert len([call for call in calls if "three.example" in call]) == 2
    for class_id in {row.class_id for row in rows}:
        per_class = [row for row in rows if row.class_id == class_id]
        assert len(per_class) == 4
        assert len({row.source_id for row in per_class}) == 2


def test_a_second_generator_covers_for_a_failed_one(tmp_path, monkeypatch):
    tool = _load_tool()
    monkeypatch.setenv("KEY_ONE", "secret-value")
    monkeypatch.setenv("KEY_THREE", "secret-value")
    monkeypatch.setattr("gravion_ai.training.generate.time.sleep", lambda _seconds: None)
    calls = []

    def fake_urlopen(request, timeout=None):
        calls.append(request.full_url)
        if "one.example" in request.full_url:
            raise OSError("upstream is down")
        answer = _answer_of(request)
        if answer == "Tiers are levels.":
            wordings = ["what are the tiers", "describe the tier levels"]
        else:
            wordings = ["tell me about gravion", "gravion explained please"]
        return _FakeResponse(
            {"choices": [{"message": {"content": json.dumps({"wordings": wordings})}}]}
        )

    monkeypatch.setattr("gravion_ai.training.generate.urllib.request.urlopen", fake_urlopen)
    out = tmp_path / "out.jsonl"

    tool.generate(
        endpoints=tool.load_endpoints(_two_train_endpoint_file(tmp_path)),
        corpus_path=_corpus(tmp_path),
        out_path=out,
        role="train",
        per_class=4,
        workers=1,
    )

    rows = tool.read_generated(out)
    assert len(rows) == 4
    assert len({row.source_id for row in rows}) == 1
    assert all("three.example" in call for call in calls if "one.example" not in call)


def test_generate_tops_up_a_class_that_has_too_few_wordings(tmp_path, monkeypatch):
    tool = _load_tool()
    monkeypatch.setenv("KEY_ONE", "secret-value")
    fake, _calls = _responder(
        {
            "Gravion is local.": ["tell me about gravion", "gravion explained please"],
            "Tiers are levels.": ["what are the tiers", "describe the tier levels"],
        }
    )
    monkeypatch.setattr("gravion_ai.training.generate.urllib.request.urlopen", fake)
    out = tmp_path / "out.jsonl"
    tool.append_wording(
        out,
        tool.GeneratedWording(
            prompt="a wording from an earlier run",
            class_id=tool.class_id_for("Gravion is local."),
        ),
    )

    tool.generate(
        endpoints=tool.load_endpoints(_endpoint_file(tmp_path)),
        corpus_path=_corpus(tmp_path),
        out_path=out,
        role="train",
        per_class=2,
        workers=1,
    )

    rows = tool.read_generated(out)
    per_class = {}
    for row in rows:
        per_class[row.class_id] = per_class.get(row.class_id, 0) + 1
    assert per_class[tool.class_id_for("Gravion is local.")] == 2
    assert per_class[tool.class_id_for("Tiers are levels.")] == 2


def test_generate_refuses_a_role_with_no_endpoint(tmp_path):
    tool = _load_tool()

    with pytest.raises(SystemExit):
        tool.generate(
            endpoints=tool.load_endpoints(_train_only_endpoint_file(tmp_path)),
            corpus_path=_corpus(tmp_path),
            out_path=tmp_path / "out.jsonl",
            role="eval",
            workers=1,
        )
