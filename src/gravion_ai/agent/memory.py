"""Local memory store: JSON file, save / recall / search. Nothing leaves the machine."""
from __future__ import annotations

import json
import time
from pathlib import Path


class Memory:
    def __init__(self, path: Path):
        self.path = Path(path)
        self.path.parent.mkdir(parents=True, exist_ok=True)
        self._items: list[dict] = []
        if self.path.exists():
            try:
                self._items = json.loads(self.path.read_text(encoding="utf-8"))
            except (json.JSONDecodeError, OSError):
                self._items = []

    def _flush(self) -> None:
        self.path.write_text(json.dumps(self._items, ensure_ascii=False, indent=2), encoding="utf-8")

    def save(self, text: str, kind: str = "note") -> dict:
        item = {"id": len(self._items) + 1, "kind": kind, "text": text.strip(),
                "saved_at": time.strftime("%Y-%m-%d %H:%M:%S")}
        self._items.append(item)
        self._flush()
        return item

    def recall(self, query: str = "") -> list[dict]:
        if not query.strip():
            return list(self._items)
        words = [w.lower() for w in query.split() if len(w) > 2]
        hits = [i for i in self._items if any(w in i["text"].lower() for w in words)]
        return hits

    def reminders(self) -> list[dict]:
        return [i for i in self._items if i["kind"] == "reminder"]
