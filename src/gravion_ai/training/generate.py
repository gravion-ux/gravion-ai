"""Generation client for widening a model's request wordings.

This module talks to whatever endpoints the caller configures. It holds
no endpoint constants, no default model list and no vendor names: the
endpoints file names base URLs, models and the environment variable
that holds each key, and the role decides whether an endpoint may
produce training wordings or only evaluation ones.

Output is append-only and resumable, so a long run survives a rate
limit or a crash.
"""

from __future__ import annotations

import hashlib
import json
import os
import time
import urllib.error
import urllib.request
from dataclasses import dataclass
from pathlib import Path

from .distill import GeneratedWording, read_generated

ROLES = ("train", "eval")
_TIMEOUT = 180.0
_RETRIES = 3
_MAX_TOKENS = 2048
_TEMPERATURE = 0.7


@dataclass(frozen=True)
class Endpoint:
    """One configured generator."""

    base_url: str
    api_key_env: str
    models: tuple[str, ...]
    role: str


def _required_text(entry: dict[str, object], key: str, index: int) -> str:
    """Read a required text field from an endpoint entry."""
    value = entry.get(key)
    if value is None:
        raise ValueError(f"endpoint {index} is missing {key}")
    if not isinstance(value, str):
        raise TypeError(f"endpoint {index} {key} must be a string")
    if not value.strip():
        raise ValueError(f"endpoint {index} is missing {key}")
    return value


def load_endpoints(path: Path | str) -> list[Endpoint]:
    """Read the endpoints file. It is never committed to the repository."""
    document = json.loads(Path(path).read_text(encoding="utf-8"))
    endpoints: list[Endpoint] = []
    for index, raw in enumerate(document.get("endpoints", [])):
        role = str(raw.get("role", "train"))
        if role not in ROLES:
            raise ValueError(f"endpoint role must be one of {ROLES}, got {role!r}")
        base_url = _required_text(raw, "base_url", index)
        api_key_env = _required_text(raw, "api_key_env", index)
        endpoints.append(
            Endpoint(
                base_url=base_url.rstrip("/"),
                api_key_env=api_key_env,
                models=tuple(str(m) for m in raw.get("models", [])),
                role=role,
            )
        )
    return endpoints


def source_id(base_url: str) -> str:
    """An opaque id for an endpoint, so runs can be told apart without naming it."""
    return hashlib.sha256(base_url.encode("utf-8")).hexdigest()[:8]


def build_request_prompt(topic: str, answer: str, count: int) -> str:
    """The instruction sent to a generator."""
    excerpt = answer.strip().replace("\n", " ")[:300]
    return (
        f"Topic: {topic}\n"
        f"Reference answer: {excerpt}\n\n"
        f"Write {count} different ways a user might phrase this request in "
        f"their own words. Each must be a single short line of plain text, "
        f"a request rather than a question about the wording, with no "
        f"punctuation at the end, no markdown, no numbering and no quotes.\n"
        f'Answer with JSON only: {{"wordings": ["...", "..."]}}'
    )


def parse_wording_list(text: str) -> list[str]:
    """Read the generator's strict JSON answer. Anything else is refused."""
    body = json.loads(text)
    wordings = body.get("wordings") if isinstance(body, dict) else None
    if not isinstance(wordings, list) or not wordings:
        raise ValueError("the generator did not return a non-empty wordings list")
    return [str(w) for w in wordings]


def request_wordings(
    endpoint: Endpoint,
    model: str,
    *,
    topic: str,
    answer: str,
    count: int,
    timeout: float = _TIMEOUT,
    retries: int = _RETRIES,
) -> list[str]:
    """Ask one generator for wordings, with bounded retries."""
    api_key = os.environ.get(endpoint.api_key_env, "")
    if not api_key:
        raise RuntimeError(f"no key in environment variable {endpoint.api_key_env}")
    payload = {
        "model": model,
        "messages": [
            {
                "role": "user",
                "content": build_request_prompt(topic, answer, count),
            }
        ],
        "max_tokens": _MAX_TOKENS,
        "temperature": _TEMPERATURE,
    }
    request = urllib.request.Request(
        f"{endpoint.base_url}/chat/completions",
        data=json.dumps(payload).encode("utf-8"),
        headers={
            "Authorization": f"Bearer {api_key}",
            "Content-Type": "application/json",
        },
        method="POST",
    )
    last_error: Exception | None = None
    for attempt in range(retries):
        try:
            with urllib.request.urlopen(request, timeout=timeout) as response:
                body = json.loads(response.read().decode("utf-8"))
            message = body["choices"][0]["message"]
            text = message.get("content") or message.get("reasoning_content") or ""
            return parse_wording_list(text)
        except (OSError, KeyError, IndexError, ValueError) as exc:
            last_error = exc
            if attempt + 1 < retries:
                time.sleep(2 ** attempt)
    raise RuntimeError(f"generator request failed after {retries} attempts: {last_error}")


def append_wording(path: Path | str, wording: GeneratedWording) -> None:
    """Append one accepted wording. The file is append-only, so a run resumes."""
    path = Path(path)
    path.parent.mkdir(parents=True, exist_ok=True)
    line = json.dumps(
        {
            "prompt": wording.prompt,
            "class_id": wording.class_id,
            "source": wording.source,
            "source_id": wording.source_id,
        },
        sort_keys=True,
    )
    with open(path, "ab") as handle:
        handle.write(line.encode("utf-8") + b"\n")


def read_wording_file(path: Path | str) -> list[GeneratedWording]:
    """Read a wording file, skipping blank and malformed lines."""
    return read_generated(path)
