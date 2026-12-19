"""Core loop: user message -> plan (backend decides) -> tool call -> result -> jawab."""
from __future__ import annotations

import os
from pathlib import Path

from .backends import GravionBackend, endpoint_from_config
from .computer import ComputerUse
from .memory import Memory
from .tools import ToolError, Tools

BASE = Path(os.environ.get("GRAVION_AGENT_HOME", Path.cwd() / ".gravion-agent"))


class GravionAgent:
    def __init__(self, base: Path = BASE, backend=None, approve=None):
        self.base = Path(base)
        self.tools = Tools(self.base / "sandbox")
        self.memory = Memory(self.base / "memory.json")
        self.computer = ComputerUse(self.base, approve=approve)
        self.backend = backend or endpoint_from_config(self.base) or GravionBackend()
        self.history: list[dict] = []
        self.last_events: list[dict] = []

    def handle(self, message: str) -> str:
        return self.handle_detailed(message)["reply"]

    def handle_detailed(self, message: str) -> dict:
        """Reply ke saath tool action events bhi — web UI me dikhane ke liye."""
        action = self.backend.decide(message, self.history)
        tool, args = action.get("tool", "reply"), action.get("args", {}) or {}
        try:
            result = self._run(tool, args)
        except ToolError as exc:
            result = str(exc)
        except Exception as exc:  # tool failure is reported, never hidden
            result = f"tool fail hua: {type(exc).__name__}: {exc}"
        say = (action.get("say") or "").strip()
        reply = f"{say}\n{result}".strip() if say and tool != "reply" else (say or result)
        self.history.append({"role": "user", "content": message})
        self.history.append({"role": "assistant", "content": reply})
        events = [] if tool == "reply" else [{
            "tool": tool,
            "args": {k: str(v)[:200] for k, v in args.items()},
            "result": result[:500],
        }]
        self.last_events = events
        return {"reply": reply, "events": events}

    def _run(self, tool: str, args: dict) -> str:
        if tool == "reply":
            return ""
        if tool == "memory_save":
            item = self.memory.save(args.get("text", ""))
            return f"yaad rakh liya (#{item['id']}): {item['text']}"
        if tool == "reminder_save":
            item = self.memory.save(args.get("text", ""), kind="reminder")
            return f"reminder note ho gaya (#{item['id']}): {item['text']}"
        if tool == "memory_recall":
            hits = self.memory.recall(args.get("query", ""))
            if not hits:
                return "is par kuch yaad nahi hai abhi."
            return "\n".join(f"#{i['id']} [{i['kind']}] {i['text']} ({i['saved_at']})" for i in hits)
        if tool == "file_write":
            return self.tools.file_write(args.get("name", "note.txt"), args.get("content", ""))
        if tool == "file_read":
            return self.tools.file_read(args.get("name", ""))
        if tool == "file_list":
            return self.tools.file_list()
        if tool == "shell":
            return self.tools.shell(args.get("command", ""))
        if tool == "web_fetch":
            return self.tools.web_fetch(args.get("url", ""))
        if tool == "browser_read":
            return self.tools.browser_read(args.get("url", ""))
        if tool == "screen_open":
            return self.computer.open(args.get("url", ""))
        if tool == "screen_elements":
            return self.computer.elements()
        if tool == "screen_screenshot":
            return self.computer.screenshot(args.get("name", "screen.png"))
        if tool == "screen_click":
            return self.computer.click(text=args.get("text", ""), selector=args.get("selector", ""))
        if tool == "screen_type":
            return self.computer.type_text(args.get("selector", ""), args.get("text", ""))
        if tool == "screen_summary":
            return self.computer.summary()
        if tool == "screen_follow":
            return self.computer.follow_link(args.get("text", ""))
        if tool == "screen_fill":
            return self.computer.fill_form(args.get("fields", {}) or {},
                                           submit=args.get("submit", ""))
        raise ToolError(f"unknown tool: {tool}")
