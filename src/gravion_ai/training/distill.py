"""Gates, class ids and merging for generated request wordings.

A generated wording is a new way to ask for an answer the model already
knows. The answer itself never moves: a wording carries a class id, and
the answer is resolved from the base corpus when the two are merged.
That makes it structurally impossible for generated text to change what
a model says.

Every gate here is a rejection, not a repair. A wording that fails a
gate is dropped and counted.
"""

from __future__ import annotations

import hashlib
import json
import re
from collections.abc import Mapping
from dataclasses import dataclass
from pathlib import Path

MIN_PROMPT_CHARS = 3
MAX_PROMPT_CHARS = 120
MIN_PROMPT_TOKENS = 2
MAX_OVERLAP = 0.8

_TOKEN_RE = re.compile(r"[a-z0-9]+")
_WHITESPACE_RE = re.compile(r"\s+")


@dataclass(frozen=True)
class GeneratedWording:
    """One accepted wording for one class."""

    prompt: str
    class_id: str
    source: str = "generated"
    source_id: str = ""


def class_id_for(answer: str) -> str:
    """A short, stable id for an answer class."""
    return hashlib.sha256(answer.encode("utf-8")).hexdigest()[:16]


def normalize_prompt(text: str) -> str:
    """Lowercase, drop punctuation and collapse whitespace."""
    lowered = text.lower()
    without_punctuation = re.sub(r"[^a-z0-9\s]+", " ", lowered)
    return _WHITESPACE_RE.sub(" ", without_punctuation).strip()


def prompt_tokens(text: str) -> frozenset[str]:
    """The distinct word tokens of a prompt."""
    return frozenset(_TOKEN_RE.findall(normalize_prompt(text)))


def overlap(a: frozenset[str], b: frozenset[str]) -> float:
    """Jaccard overlap of two token sets; 0.0 when either is empty."""
    if not a or not b:
        return 0.0
    return len(a & b) / len(a | b)


def reject_reason(
    prompt: str,
    *,
    class_id: str,
    known_class_ids: set[str],
    base_prompts: set[str],
    heldout_prompts: set[str],
    accepted: list[GeneratedWording],
    max_overlap: float = MAX_OVERLAP,
    heldout_by_class_id: Mapping[str, set[str]] | None = None,
) -> str | None:
    """Why a wording is refused, or None when it is accepted.

    ``base_prompts`` and ``heldout_prompts`` hold normalized prompts.
    ``heldout_by_class_id`` maps a class id to its own held-out prompts,
    so a wording that merely resembles one of them is refused as well.
    """
    text = (prompt or "").strip()
    if len(text) < MIN_PROMPT_CHARS:
        return "too short"
    if len(text) > MAX_PROMPT_CHARS:
        return "too long"
    if len(prompt_tokens(text)) < MIN_PROMPT_TOKENS:
        return "too few words"
    if "\n" in text or "```" in text or "http://" in text or "https://" in text:
        return "not a plain request"
    if class_id not in known_class_ids:
        return "unknown class"
    normalized = normalize_prompt(text)
    if normalized in heldout_prompts:
        return "held-out wording"
    if normalized in base_prompts:
        return "duplicate wording"
    tokens = prompt_tokens(text)
    own_heldout = (heldout_by_class_id or {}).get(class_id, set())
    for heldout in sorted(own_heldout):
        if overlap(tokens, prompt_tokens(heldout)) >= max_overlap:
            return "overlaps a held-out wording"
    for wording in accepted:
        if wording.class_id != class_id:
            continue
        if overlap(tokens, prompt_tokens(wording.prompt)) >= max_overlap:
            return "overlaps an accepted wording"
    return None


def merge_examples(
    base: list[tuple[str, str]],
    generated: list[GeneratedWording],
    *,
    answers_by_class_id: dict[str, str],
) -> list[tuple[str, str]]:
    """The base examples, in their original order, plus the generated ones.

    The base order is preserved so that a before/after comparison
    measures the new data rather than a reshuffle. Generated wordings
    are appended ordered by class id and wording, so the result is
    byte-identical on every machine.
    """
    merged = list(base)
    used = {normalize_prompt(prompt): answer for prompt, answer in base}
    additions = []
    for wording in generated:
        answer = answers_by_class_id.get(wording.class_id)
        if answer is None:
            continue
        key = normalize_prompt(wording.prompt)
        if key in used:
            # The same request already belongs to another answer. Training
            # refuses contradictory data, so the wording is dropped.
            continue
        used[key] = answer
        additions.append((wording.class_id, key, wording.prompt, answer))
    additions.sort()
    merged.extend((prompt, answer) for _, _, prompt, answer in additions)
    return merged


def split_holdout(
    examples: list[tuple[str, str]],
) -> tuple[list[tuple[str, str]], list[tuple[str, str]]]:
    """Hold out one wording per class, chosen deterministically."""
    by_class: dict[str, list[tuple[str, str]]] = {}
    for prompt, answer in examples:
        by_class.setdefault(answer, []).append((prompt, answer))
    heldout: list[tuple[str, str]] = []
    heldout_prompts: set[str] = set()
    for rows in by_class.values():
        if len(rows) < 2:
            continue
        chosen = min(rows, key=lambda row: hashlib.sha256(row[0].encode("utf-8")).hexdigest())
        heldout.append(chosen)
        heldout_prompts.add(chosen[0])
    train = [row for row in examples if row[0] not in heldout_prompts]
    return train, heldout


def read_generated(path: Path | str) -> list[GeneratedWording]:
    """Read a generated wording file, skipping blank and malformed lines."""
    rows: list[GeneratedWording] = []
    for line in Path(path).read_text(encoding="utf-8").splitlines():
        if not line.strip():
            continue
        try:
            record = json.loads(line)
        except json.JSONDecodeError:
            continue
        if not isinstance(record, dict):
            continue
        rows.append(
            GeneratedWording(
                prompt=str(record.get("prompt", "")),
                class_id=str(record.get("class_id", "")),
                source=str(record.get("source", "generated")),
                source_id=str(record.get("source_id", "")),
            )
        )
    return rows
