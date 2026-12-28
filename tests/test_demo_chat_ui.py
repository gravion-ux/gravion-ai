"""Live browser demo chat UI (docs/demo) stays modern, honest and on-brand."""

from pathlib import Path

DEMO = Path(__file__).resolve().parents[1] / "docs" / "demo"


def _read(name: str) -> str:
    return (DEMO / name).read_text(encoding="utf-8")


def test_demo_chat_ui_structure() -> None:
    html = _read("index.html")
    for marker in (
        'id="modules"',
        'id="messages"',
        'id="prompt"',
        'id="run"',
        'id="clear"',
        'id="theme"',
        "Gravion AI",
        "Priyanshu Kumar Thakur",
        "https://gravion-ux.github.io/gravion-ai/",
    ):
        assert marker in html, marker
    # Responsive + both themes are part of the shipped UI contract.
    assert "@media (max-width:820px)" in html
    assert 'html[data-theme="light"]' in html


def test_demo_chat_ui_behaviour() -> None:
    js = _read("app.js")
    for marker in (
        "typing",            # typing indicator
        "addMessage",        # chat bubbles / history
        "confidence",        # per-answer confidence meta
        "shiftKey",  # Enter sends, Shift+Enter newline
        "demo-data.json",    # bundled browser weights
        "GravionBrowserModel",
    ):
        assert marker in js, marker


def test_demo_chat_ui_no_third_party_brands() -> None:
    combined = (_read("index.html") + _read("app.js")).lower()
    for brand in ("openai", "chatgpt", "claude", "gemini", "anthropic", "llama", "mistral"):
        assert brand not in combined, brand
