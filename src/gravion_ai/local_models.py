"""Work with the locally installed models in the Gravion model store.

The store lives outside the repository: the weights, the manifests and the
notice that credits the weights are local files. Nothing in this module names
a provider, an endpoint or a model — the manifest of a slot is the only place
that knows which weights are installed, and it is never committed.

Three questions are answered here, and every answer is a measurement: what is
installed, is it intact, and can this machine host it. Asking a slot returns
the answer together with the time it took and the tokens it used.
"""

from __future__ import annotations

from pathlib import Path
from typing import Any

from .errors import GravionError
from .model_store import (
    Metrics,
    ModelServer,
    capacity_report,
    discover_slots,
    host_resources,
    measure_completion,
    register_slot,
    verify_slot,
)

__all__ = [
    "ask_slot",
    "register_slot_in_store",
    "slot_status",
]


def _slots(store: Path | str | None = None, slot: str | None = None) -> list:
    """The installed slots, optionally narrowed to one name."""
    slots = discover_slots(store)
    if slot:
        slots = [item for item in slots if item.slot == slot]
        if not slots:
            raise GravionError(f"no local model slot named {slot!r} is installed")
    return slots


def slot_status(*, store: Path | str | None = None, slot: str | None = None) -> dict[str, Any]:
    """What is installed, is it intact, and can this machine host it.

    The report is JSON-serialisable and holds no credential: the slot name,
    the format, the parameter count, the quantization, the context length, the
    verification status and the capacity verdict.
    """
    slots = _slots(store, slot)
    host = host_resources()
    entries = []
    for item in slots:
        verification = verify_slot(item)
        capacity = capacity_report(item, host)
        entries.append(
            {
                "slot": item.slot,
                "display_name": item.name,
                "format": item.format,
                "parameter_count": item.parameter_count,
                "quantization": item.quantization,
                "context_length": item.context_length,
                "directory": str(item.directory),
                "verification": verification["status"],
                "verification_detail": verification,
                "capacity_verdict": capacity["verdict"],
                "capacity_detail": capacity,
                "weights_bytes": capacity["weights_bytes"],
                "required_memory_bytes": capacity["required_memory_bytes"],
                "reasons": capacity["reasons"],
            }
        )
    return {
        "store": str(store) if store else "",
        "count": len(entries),
        "host": host,
        "slots": entries,
    }


def register_slot_in_store(
    directory: Path | str,
    *,
    slot: str,
    store: Path | str | None = None,
    parameter_count: int = 0,
    quantization: str = "",
    context_length: int = 0,
    display_name: str = "",
    server: tuple[str, ...] = (),
    attribution: str = "",
    model_format: str = "gguf",
    copy: bool = False,
) -> dict[str, Any]:
    """Write a manifest for a directory of weights and report what was written.

    The weights are never loaded here: only their size and digest are read, so
    registering a thirty-billion-parameter model costs a hash pass rather than
    the memory a model would need.
    """
    try:
        registered = register_slot(
            directory,
            slot=slot,
            parameter_count=parameter_count,
            quantization=quantization,
            context_length=context_length,
            display_name=display_name,
            server=server,
            attribution=attribution,
            store=store,
            model_format=model_format,
            copy=copy,
        )
    except (OSError, TypeError, ValueError) as exc:
        raise GravionError(str(exc)) from exc
    return {
        "slot": registered.slot,
        "display_name": registered.name,
        "directory": str(registered.directory),
        "format": registered.format,
        "parameter_count": registered.parameter_count,
        "quantization": registered.quantization,
        "context_length": registered.context_length,
        "attribution": registered.attribution,
        "files": [
            {"name": item.name, "bytes": item.bytes, "sha256": item.sha256}
            for item in registered.files
        ],
    }


def ask_slot(
    prompt: str,
    *,
    slot: str,
    store: Path | str | None = None,
    timeout: float = 120.0,
) -> dict[str, Any]:
    """Ask a locally served model and return its answer with the measurements.

    The server is started from the command the manifest names and is always
    stopped again, including after a failure. The request never leaves the
    loopback interface.
    """
    if not isinstance(prompt, str) or not prompt.strip():
        raise GravionError("the prompt must not be empty")
    slots = _slots(store, slot)
    model_slot = slots[0]
    metrics = Metrics()
    try:
        with ModelServer(model_slot).running() as server:
            client = server.client(model=model_slot.slot)
            answer = measure_completion(
                client, prompt, metrics=metrics, label=model_slot.slot
            )
    except (OSError, RuntimeError, ValueError) as exc:
        raise GravionError(f"the local model could not be reached: {exc}") from exc
    return {
        "slot": model_slot.slot,
        "content": answer["content"],
        "latency_seconds": answer["latency_seconds"],
        "tokens": answer["tokens"],
        "metrics": metrics.summary(),
    }
