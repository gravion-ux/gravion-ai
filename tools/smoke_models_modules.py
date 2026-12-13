#!/usr/bin/env python3
"""Smoke test: every model in models.json + every module entry point.

Author: Priyanshu Kumar Thakur
Run: .venv/bin/python tools/smoke_models_modules.py
Exit 0 = all pass, 1 = any fail.
"""
from __future__ import annotations

import sys
from pathlib import Path

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT / "src"))

from gravion_ai.catalog import ModelCatalog  # noqa: E402
from gravion_ai.core_model import GENERATIVE_MODEL_IDS, load_bundled_model  # noqa: E402
from gravion_ai.generative import compose_melody, generate_thumbnail  # noqa: E402
from gravion_ai.providers import GravionCoreProvider  # noqa: E402
from gravion_ai.registry import ModuleContext, default_registry  # noqa: E402

MODULE_PROMPTS = {
    "chat": "Hello, what can you do?",
    "support": "What are your opening hours?",
    "coder": "Write a python function that adds two numbers",
    "image": "Draw a square logo for a bakery",
    "music": "Compose a calm 30 seconds track",
    "video": "Create a vertical 15 seconds video of a sunrise",
    "website-builder": "Build a landing page for a bakery, pages: home, about",
    "cyber": "Triage: alert from 10.0.0.8 severity: high",
    "agentic": "Plan an agent that checks email and drafts replies",
    "translation": "translate to hindi: thank you",
    "summarization": "summarize: Cats sleep for long hours each day. Cats also groom themselves carefully. Dogs need daily walks and training. Birds sing at dawn in spring.",
    "retrieval": "query: how do cats groom\npassage: Cats groom themselves with their tongues.\npassage: Dogs enjoy long walks in parks.",
    "data-analysis": "analyze these numbers: 4, 8, 15, 16, 23, 42",
    "document-qa": "document: The library opens at nine in the morning. It closes at eight in the evening.\nquestion: when does the library open",
    "all-in-one": "coder: write a python function that adds two numbers",
}

# model id -> a prompt in its capability area
MODEL_PROMPTS = {
    "gravion-core": "Hello",
    "gravion-chat": "Hello, how are you?",
    "gravion-support": "check the status of an order",
    "gravion-review": "review this code for bugs",
    "gravion-code": "Write a python function",
    "gravion-builder": "Build a landing page",
    "gravion-vision": "Draw a logo",
    "gravion-video": "Create a short video",
    "gravion-audio": "Compose a track",
    "gravion-shield": "Analyse this alert",
    "gravion-agent": "Plan an agent",
    "gravion-translate": "translate thank you into hindi",
    "gravion-summary": "summarize a long article briefly",
    "gravion-search": "explain how search ranking works",
    "gravion-analyst": "explain mean median and mode",
    "gravion-docqa": "answer a question from a document",
    "gravion-omni": "Hello",
}


def main() -> int:
    failures: list[str] = []
    catalog = ModelCatalog.load()
    provider = GravionCoreProvider()

    print("== Models ==")
    for entry in catalog.list():
        try:
            got = catalog.get(entry.id)
            assert got is not None and got.id == entry.id, "catalog get failed"
            if entry.id in GENERATIVE_MODEL_IDS:
                # Tiny generative models: sample bounded output and
                # verify catalog count/hash against stored weights.
                import json as _json

                from gravion_ai.core_model import _weights_sha256, count_parameters

                wpath = ROOT / "src" / "gravion_ai" / entry.weights_artifact
                artifact = _json.loads(wpath.read_text(encoding="utf-8"))
                assert count_parameters(artifact) == entry.parameter_count
                assert _weights_sha256(artifact) == entry.weights_sha256
                if entry.id == "gravion-canvas":
                    out_len = len(generate_thumbnail(
                        "sunset", seed=1, size=64).tobytes())
                else:
                    out_len = len(compose_melody(steps=16, seed=1))
                assert out_len > 0
                print(f"PASS model {entry.id} params={entry.parameter_count} out_len={out_len}")
                continue
            # weights artifact + sha + param count computed from stored weights
            if entry.weights_included:
                assert entry.weights_artifact, "missing weights_artifact"
                wpath = ROOT / "src" / "gravion_ai" / entry.weights_artifact
                assert wpath.exists(), f"weights file missing: {wpath}"
                loaded = load_bundled_model(entry.id)
                # catalog weights_sha256 is the artifact-internal weights
                # hash (core_model._weights_sha256), not the file-bytes hash.
                assert loaded.weights_sha256 == entry.weights_sha256, (
                    f"weights sha mismatch {loaded.weights_sha256} != {entry.weights_sha256}"
                )
                assert loaded is not None, "load_bundled_model returned None"
                assert loaded.parameter_count == entry.parameter_count, (
                    f"param count mismatch loaded={loaded.parameter_count} catalog={entry.parameter_count}"
                )
            # resolution via provider complete()
            prompt = MODEL_PROMPTS.get(entry.id, "Hello")
            out = provider.complete(
                [{"role": "system", "content": "You are Gravion."},
                 {"role": "user", "content": prompt}],
                model=entry.id,
            )
            assert isinstance(out, str) and out.strip(), "empty provider output"
            print(f"PASS model {entry.id} params={entry.parameter_count} out_len={len(out)}")
        except Exception as exc:  # noqa: BLE001
            failures.append(f"model {entry.id}: {exc}")
            print(f"FAIL model {entry.id}: {exc}")

    print("\n== Modules ==")
    registry = default_registry()
    # map capability -> first serving model id for context
    for manifest in registry.list():
        name = manifest.name
        try:
            module = registry.instantiate(name)
            # pick a model serving this module type (all-in-one needs omni)
            if name == "all-in-one":
                model_id = "gravion-omni"
            else:
                serving = catalog.models_for(manifest.type.value)
                assert serving, f"no model serves {manifest.type.value}"
                model_id = serving[0].id
            ctx = ModuleContext("You are Gravion. Be helpful.", provider, model=model_id)
            prompt = MODULE_PROMPTS.get(name, "Hello")
            out = module.run(ctx, prompt)
            assert isinstance(out, str) and out.strip(), "empty module output"
            print(f"PASS module {name} model={model_id} out_len={len(out)}")
        except Exception as exc:  # noqa: BLE001
            failures.append(f"module {name}: {exc}")
            print(f"FAIL module {name}: {exc}")

    print(f"\n{'ALL PASS' if not failures else 'FAILURES: ' + '; '.join(failures)}")
    return 0 if not failures else 1


if __name__ == "__main__":
    raise SystemExit(main())
