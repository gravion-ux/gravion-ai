"""Generate extra request wordings for the classes a corpus already has.

The generator is configured entirely by an endpoints file that is never
committed: it names base URLs, models and the environment variable that
holds each key, and the role of each endpoint. Training wordings come
from endpoints with the ``train`` role. Evaluation wordings come from
endpoints with the ``eval`` role, and they are written to their own file
so they can never reach a training set.

Nothing here names a provider. The endpoints file is the only place
that knows where the requests go.
"""

from __future__ import annotations

import argparse
import json
import sys
import threading
from concurrent.futures import ThreadPoolExecutor
from pathlib import Path

ROOT = Path(__file__).resolve().parent.parent
sys.path.insert(0, str(ROOT / "src"))

from gravion_ai.training.distill import (
    GeneratedWording,
    class_id_for,
    normalize_prompt,
    read_generated,
    reject_reason,
)
from gravion_ai.training.generate import (
    Endpoint,
    append_wording,
    load_endpoints,
    request_wordings,
    source_id,
)

DEFAULT_PER_CLASS = 4


def load_classes(corpus_path: Path | str) -> list[tuple[str, str]]:
    """The distinct answer classes of a corpus, in a stable order."""
    classes: dict[str, str] = {}
    for line in Path(corpus_path).read_text(encoding="utf-8").splitlines():
        if not line.strip():
            continue
        row = json.loads(line)
        answer = str(row["completion"])
        classes.setdefault(class_id_for(answer), answer)
    return sorted(classes.items())


def load_base_prompts(corpus_path: Path | str) -> set[str]:
    """The normalized requests the corpus already trains on."""
    prompts: set[str] = set()
    for line in Path(corpus_path).read_text(encoding="utf-8").splitlines():
        if not line.strip():
            continue
        row = json.loads(line)
        prompts.add(normalize_prompt(str(row["prompt"])))
    return prompts


def load_heldout(path: Path | str | None) -> tuple[set[str], dict[str, set[str]]]:
    """The held-out requests of a corpus: all of them, and by class."""
    every: set[str] = set()
    by_class: dict[str, set[str]] = {}
    if path is None or not Path(path).exists():
        return every, by_class
    for line in Path(path).read_text(encoding="utf-8").splitlines():
        if not line.strip():
            continue
        row = json.loads(line)
        prompt = normalize_prompt(str(row["prompt"]))
        every.add(prompt)
        by_class.setdefault(class_id_for(str(row["completion"])), set()).add(prompt)
    return every, by_class


def _read_eval_rows(path: Path) -> list[dict[str, object]]:
    """Read the evaluation rows of an earlier run, skipping malformed lines."""
    rows: list[dict[str, object]] = []
    for line in path.read_text(encoding="utf-8").splitlines():
        if not line.strip():
            continue
        try:
            record = json.loads(line)
        except json.JSONDecodeError:
            continue
        if isinstance(record, dict):
            rows.append(record)
    return rows


def _prior_wordings(out: Path, role: str) -> list[GeneratedWording]:
    """The wordings an earlier run already wrote, for the given role."""
    if not out.exists():
        return []
    if role == "eval":
        # An evaluation row carries the answer, so its class id is recovered
        # from that answer rather than stored in the row.
        return [
            GeneratedWording(
                prompt=str(row.get("prompt", "")),
                class_id=class_id_for(str(row.get("completion", ""))),
                source="generated",
                source_id="",
            )
            for row in _read_eval_rows(out)
        ]
    return read_generated(out)


def _write_eval_row(path: Path, model_tag: str, prompt: str, completion: str) -> None:
    """Append one evaluation row. The answer comes from the corpus."""
    path.parent.mkdir(parents=True, exist_ok=True)
    line = json.dumps(
        {"model": model_tag, "prompt": prompt, "completion": completion},
        sort_keys=True,
    )
    with open(path, "ab") as handle:
        handle.write(line.encode("utf-8") + b"\n")


def _shares(per_class: int, count: int) -> list[int]:
    """How many wordings each generator contributes, in order.

    Every configured generator contributes its share, so the wordings of one
    class come from more than one style of phrasing. When a generator
    delivers less than its share, the next one covers the difference.
    """
    base, extra = divmod(per_class, count)
    return [base + (1 if index < extra else 0) for index in range(count)]


def _generate_for_class(
    class_id: str,
    answer: str,
    endpoints: list[tuple[Endpoint, str]],
    *,
    per_class: int,
    known_class_ids: set[str],
    base_prompts: set[str],
    heldout_prompts: set[str],
    heldout_by_class: dict[str, set[str]],
    accepted: list[GeneratedWording],
    used_prompts: set[str],
) -> tuple[list[GeneratedWording], dict[str, int]]:
    """Ask each endpoint for its share until enough wordings are accepted."""
    collected: list[GeneratedWording] = []
    counts: dict[str, int] = {}
    taken = set(used_prompts)
    shares = _shares(per_class, len(endpoints))
    deficit = 0
    for index, (endpoint, model) in enumerate(endpoints):
        if len(collected) >= per_class:
            break
        quota = min(per_class - len(collected), shares[index] + deficit)
        if quota <= 0:
            continue
        try:
            candidates = request_wordings(
                endpoint,
                model,
                topic=answer[:80],
                answer=answer,
                count=quota,
            )
        except RuntimeError:
            counts["failed"] = counts.get("failed", 0) + 1
            deficit = quota
            continue
        accepted_here = 0
        for candidate in candidates:
            text = candidate.strip()
            reason = reject_reason(
                text,
                class_id=class_id,
                known_class_ids=known_class_ids,
                base_prompts=base_prompts | taken,
                heldout_prompts=heldout_prompts,
                accepted=accepted + collected,
                heldout_by_class_id=heldout_by_class,
            )
            if reason is not None:
                counts[reason] = counts.get(reason, 0) + 1
                continue
            collected.append(
                GeneratedWording(
                    prompt=text,
                    class_id=class_id,
                    source="generated",
                    source_id=source_id(endpoint.base_url),
                )
            )
            taken.add(normalize_prompt(text))
            accepted_here += 1
            if accepted_here >= quota or len(collected) >= per_class:
                break
        deficit = quota - accepted_here
    return collected, counts


def generate(
    *,
    endpoints: list[Endpoint],
    corpus_path: Path | str,
    out_path: Path | str,
    role: str,
    per_class: int = DEFAULT_PER_CLASS,
    limit: int | None = None,
    heldout_path: Path | str | None = None,
    model_tag: str = "",
    workers: int = 4,
) -> dict[str, object]:
    """Generate the wordings for the corpus classes and write them out."""
    chosen = [endpoint for endpoint in endpoints if endpoint.role == role]
    if not chosen:
        raise SystemExit(f"no endpoint has the {role!r} role")
    pairs = [(endpoint, model) for endpoint in chosen for model in endpoint.models]
    if not pairs:
        raise SystemExit(f"no endpoint with the {role!r} role names a model")

    classes = load_classes(corpus_path)
    if limit is not None:
        classes = classes[:limit]
    known_class_ids = {class_id for class_id, _ in classes}
    base_prompts = load_base_prompts(corpus_path)
    heldout_prompts, heldout_by_class = load_heldout(heldout_path)

    out = Path(out_path)
    existing = _prior_wordings(out, role)
    accepted = list(existing)
    counts_by_class: dict[str, int] = {}
    for wording in existing:
        counts_by_class[wording.class_id] = counts_by_class.get(wording.class_id, 0) + 1
    done_classes = {
        class_id for class_id, count in counts_by_class.items() if count >= per_class
    }
    used_prompts = {normalize_prompt(wording.prompt) for wording in existing}

    todo = [
        (class_id, answer, per_class - counts_by_class.get(class_id, 0))
        for class_id, answer in classes
        if class_id not in done_classes
    ]
    lock = threading.Lock()
    totals: dict[str, int] = {}
    written = 0

    def run(item):
        class_id, answer, target = item
        return _generate_for_class(
            class_id,
            answer,
            pairs,
            per_class=target,
            known_class_ids=known_class_ids,
            base_prompts=base_prompts,
            heldout_prompts=heldout_prompts,
            heldout_by_class=heldout_by_class,
            accepted=accepted,
            used_prompts=used_prompts,
        )

    answers_by_class = dict(classes)
    with ThreadPoolExecutor(max_workers=workers) as pool:
        for collected, counts in pool.map(run, todo):
            with lock:
                for wording in collected:
                    key = normalize_prompt(wording.prompt)
                    if key in used_prompts:
                        # Another class already owns this request. Training
                        # refuses contradictory data, so it is dropped here.
                        totals["duplicate wording"] = totals.get("duplicate wording", 0) + 1
                        continue
                    used_prompts.add(key)
                    if role == "eval":
                        answer = answers_by_class.get(wording.class_id)
                        if answer is None:
                            continue
                        _write_eval_row(out, model_tag, wording.prompt, answer)
                    else:
                        append_wording(out, wording)
                    written += 1
                for reason, count in counts.items():
                    totals[reason] = totals.get(reason, 0) + count

    return {
        "classes": len(classes),
        "generated": written,
        "already_present": len(existing),
        "rejected": totals,
    }


def main(argv: list[str] | None = None) -> int:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--endpoints", required=True, help="the endpoints file to read")
    parser.add_argument("--corpus", required=True, help="the corpus whose classes to cover")
    parser.add_argument("--out", required=True, help="the file to write")
    parser.add_argument("--role", choices=("train", "eval"), default="train")
    parser.add_argument("--per-class", type=int, default=DEFAULT_PER_CLASS)
    parser.add_argument("--limit", type=int, default=None, help="stop after this many classes")
    parser.add_argument("--heldout", default=None, help="the held-out requests to stay clear of")
    parser.add_argument("--model-tag", default="", help="the model name for evaluation rows")
    parser.add_argument("--workers", type=int, default=4)
    args = parser.parse_args(argv)

    endpoints = load_endpoints(args.endpoints)
    report = generate(
        endpoints=endpoints,
        corpus_path=args.corpus,
        out_path=args.out,
        role=args.role,
        per_class=args.per_class,
        limit=args.limit,
        heldout_path=args.heldout,
        model_tag=args.model_tag,
        workers=args.workers,
    )
    print(json.dumps(report, sort_keys=True))
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
