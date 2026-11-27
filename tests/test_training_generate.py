import json

import pytest

from gravion_ai.training.distill import GeneratedWording
from gravion_ai.training.generate import (
    Endpoint,
    append_wording,
    build_request_prompt,
    load_endpoints,
    parse_wording_list,
    read_wording_file,
    request_wordings,
    source_id,
)


class _FakeResponse:
    def __init__(self, payload):
        self._body = json.dumps(payload).encode("utf-8")

    def read(self):
        return self._body

    def __enter__(self):
        return self

    def __exit__(self, *_exc):
        return False


def _endpoint(**overrides):
    values = {
        "base_url": "https://one.example/v1",
        "api_key_env": "KEY_ONE",
        "models": ("m-a",),
        "role": "train",
    }
    values.update(overrides)
    return Endpoint(**values)


def test_load_endpoints_reads_roles_and_models(tmp_path):
    path = tmp_path / "endpoints.json"
    path.write_text(
        json.dumps(
            {
                "endpoints": [
                    {
                        "base_url": "https://one.example/v1",
                        "api_key_env": "KEY_ONE",
                        "models": ["m-a", "m-b"],
                        "role": "train",
                    },
                    {
                        "base_url": "https://two.example/v1",
                        "api_key_env": "KEY_TWO",
                        "models": ["m-c"],
                        "role": "eval",
                    },
                ]
            }
        ),
        encoding="utf-8",
    )

    endpoints = load_endpoints(path)

    assert [e.role for e in endpoints] == ["train", "eval"]
    assert endpoints[0].models == ("m-a", "m-b")
    assert endpoints[1].api_key_env == "KEY_TWO"


def test_load_endpoints_rejects_an_unknown_role(tmp_path):
    path = tmp_path / "endpoints.json"
    path.write_text(
        json.dumps(
            {
                "endpoints": [
                    {"base_url": "https://one.example/v1", "api_key_env": "K",
                     "models": ["m"], "role": "other"}
                ]
            }
        ),
        encoding="utf-8",
    )

    with pytest.raises(ValueError, match="role"):
        load_endpoints(path)


def test_load_endpoints_rejects_an_entry_without_a_base_url(tmp_path):
    path = tmp_path / "endpoints.json"
    path.write_text(
        json.dumps(
            {"endpoints": [{"api_key_env": "K", "models": ["m"], "role": "train"}]}
        ),
        encoding="utf-8",
    )

    with pytest.raises(ValueError, match="base_url"):
        load_endpoints(path)


def test_source_id_is_stable_and_opaque():
    assert source_id("https://one.example/v1") == source_id("https://one.example/v1")
    assert source_id("https://one.example/v1") != source_id("https://two.example/v1")
    assert len(source_id("https://one.example/v1")) == 8
    assert "one" not in source_id("https://one.example/v1")


def test_request_prompt_asks_for_plain_wordings():
    prompt = build_request_prompt("gravion core", "Gravion Core is the built-in model.", 4)
    assert "gravion core" in prompt
    assert "4" in prompt


def test_parse_wording_list_reads_strict_json():
    assert parse_wording_list('{"wordings": ["a", "b"]}') == ["a", "b"]


def test_parse_wording_list_refuses_anything_else():
    with pytest.raises(ValueError):
        parse_wording_list("not json")
    with pytest.raises(ValueError):
        parse_wording_list('{"wordings": "a"}')
    with pytest.raises(ValueError):
        parse_wording_list('["a", "b"]')
    with pytest.raises(ValueError):
        parse_wording_list('{"wordings": []}')


def test_append_and_read_round_trip(tmp_path):
    path = tmp_path / "out.jsonl"
    append_wording(path, GeneratedWording(prompt="how does it work", class_id="abc123"))
    append_wording(path, GeneratedWording(prompt="tell me more", class_id="abc123", source_id="deadbeef"))

    rows = read_wording_file(path)

    assert [r.prompt for r in rows] == ["how does it work", "tell me more"]
    assert rows[0].source == "generated"
    assert rows[1].source_id == "deadbeef"
    raw = path.read_bytes()
    assert not raw.startswith(b"\xef\xbb\xbf")
    assert raw.endswith(b"\n")


def test_append_wording_creates_the_parent_directory(tmp_path):
    path = tmp_path / "nested" / "deeper" / "out.jsonl"

    append_wording(path, GeneratedWording(prompt="tell me more", class_id="abc123"))

    assert path.exists()
    assert len(read_wording_file(path)) == 1


def test_request_wordings_asks_the_endpoint_and_parses_the_answer(monkeypatch):
    monkeypatch.setenv("KEY_ONE", "secret-value")
    captured = {}

    def fake_urlopen(request, timeout=None):
        captured["url"] = request.full_url
        captured["body"] = json.loads(request.data.decode("utf-8"))
        captured["auth"] = request.get_header("Authorization")
        return _FakeResponse(
            {"choices": [{"message": {"content": '{"wordings": ["one", "two"]}'}}]}
        )

    monkeypatch.setattr("gravion_ai.training.generate.urllib.request.urlopen", fake_urlopen)

    wordings = request_wordings(
        _endpoint(), "m-a", topic="gravion core", answer="Core is local.", count=2
    )

    assert wordings == ["one", "two"]
    assert captured["url"] == "https://one.example/v1/chat/completions"
    assert captured["body"]["model"] == "m-a"
    assert captured["body"]["messages"][0]["role"] == "user"
    assert captured["auth"] == "Bearer secret-value"


def test_request_wordings_reads_the_reasoning_field_when_content_is_empty(monkeypatch):
    monkeypatch.setenv("KEY_ONE", "secret-value")
    monkeypatch.setattr(
        "gravion_ai.training.generate.urllib.request.urlopen",
        lambda request, timeout=None: _FakeResponse(
            {"choices": [{"message": {"content": "", "reasoning_content": '{"wordings": ["r"]}'}}]}
        ),
    )

    wordings = request_wordings(
        _endpoint(), "m-a", topic="gravion core", answer="Core is local.", count=1
    )

    assert wordings == ["r"]


def test_request_wordings_without_a_key_is_refused(monkeypatch):
    monkeypatch.delenv("KEY_ONE", raising=False)

    with pytest.raises(RuntimeError, match="KEY_ONE"):
        request_wordings(
            _endpoint(), "m-a", topic="gravion core", answer="Core is local.", count=1
        )


def test_request_wordings_retries_then_gives_up(monkeypatch):
    monkeypatch.setenv("KEY_ONE", "secret-value")
    monkeypatch.setattr("gravion_ai.training.generate.time.sleep", lambda _seconds: None)
    attempts = []

    def fake_urlopen(request, timeout=None):
        attempts.append(request.full_url)
        raise OSError("upstream is unavailable")

    monkeypatch.setattr("gravion_ai.training.generate.urllib.request.urlopen", fake_urlopen)

    with pytest.raises(RuntimeError, match="after 2 attempts"):
        request_wordings(
            _endpoint(),
            "m-a",
            topic="gravion core",
            answer="Core is local.",
            count=1,
            retries=2,
        )

    assert len(attempts) == 2
