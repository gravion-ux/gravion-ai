"""Pluggable model backends.

1. DeterministicRouter — no model at all. Keyword intent routing, so the
   basic tools work offline with zero setup. This is the honest default:
   Gravion's own classifier is a small intent router, not a big model.
2. EndpointBackend — any chat-completions style endpoint the user connects
   with their own key (BYOK). Generic by design; no vendor is baked in.
   Configure via environment:
     GRAVION_AGENT_ENDPOINT_URL   e.g. https://example.com/v1/chat/completions
     GRAVION_AGENT_ENDPOINT_KEY   user's own key
     GRAVION_AGENT_ENDPOINT_MODEL model name at that endpoint
"""
from __future__ import annotations

import json
import os
import re
import urllib.request

# An action is {"tool": name, "args": {...}, "say": optional reply text}
TOOL_NAMES = ["memory_save", "memory_recall", "reminder_save", "file_write",
              "file_read", "file_list", "shell", "web_fetch", "browser_read",
              "screen_open", "screen_elements", "screen_screenshot",
              "screen_click", "screen_type", "screen_summary",
              "screen_follow", "screen_fill", "reply"]


class DeterministicRouter:
    name = "deterministic (no model)"

    def decide(self, message: str, history: list[dict]) -> dict:
        m = message.strip()
        low = m.lower()

        url = re.search(r"(?:https?|file)://\S+", m)
        if url and any(w in low for w in ("screen", "computer", "chalao page", "page chalao")):
            return {"tool": "screen_open", "args": {"url": url.group(0)}}
        if any(w in low for w in ("screen par kya hai", "elements dikhao", "screen elements")):
            return {"tool": "screen_elements", "args": {}}
        if "screenshot" in low:
            return {"tool": "screen_screenshot", "args": {}}
        click = re.match(r"(?:click karo|click)\s*[:\-]?\s*(.+)", m, re.I)
        if click:
            return {"tool": "screen_click", "args": {"text": click.group(1).strip()}}
        typ = re.match(r"(?:type karo|type)\s+(#[^\s:]+)\s*[:\-]?\s*(.+)", m, re.I)
        if typ:
            return {"tool": "screen_type", "args": {"selector": typ.group(1), "text": typ.group(2)}}
        if any(w in low for w in ("page summary", "summary dikhao", "page par kya hai")):
            return {"tool": "screen_summary", "args": {}}
        follow = re.match(r"(?:link follow karo|link kholo|follow link)\s*[:\-]?\s*(.+)", m, re.I)
        if follow:
            return {"tool": "screen_follow", "args": {"text": follow.group(1).strip()}}
        fill = re.match(r"(?:form bharo|fill form)\s*[:\-]?\s*(.+)", m, re.I)
        if fill:
            fields, submit = {}, ""
            for part in fill.group(1).split(","):
                if "=" in part:
                    sel, val = part.split("=", 1)
                    sel, val = sel.strip(), val.strip()
                    if sel.lower() == "submit":
                        submit = val
                    elif sel:
                        fields[sel] = val
            return {"tool": "screen_fill", "args": {"fields": fields, "submit": submit}}
        if url and any(w in low for w in ("browser", "page kholo", "open")):
            return {"tool": "browser_read", "args": {"url": url.group(0)}}
        if url:
            return {"tool": "web_fetch", "args": {"url": url.group(0)}}

        for prefix in ("yaad rakho", "remember", "note karo", "note kar lo"):
            if low.startswith(prefix):
                return {"tool": "memory_save", "args": {"text": m[len(prefix):].strip(" :")}}
        for prefix in ("reminder", "yaad dilana", "remind"):
            if low.startswith(prefix):
                return {"tool": "reminder_save", "args": {"text": m[len(prefix):].strip(" :")}}
        if any(w in low for w in ("kya yaad hai", "recall", "yaad hai kya", "notes dikhao")):
            q = re.sub(r"(kya yaad hai|recall|yaad hai kya|notes dikhao)", "", low).strip(" ?")
            return {"tool": "memory_recall", "args": {"query": q}}

        write = re.match(r"(?:file banao|write file|file likho)\s+([^\s:]+)\s*[:\-]?\s*(.*)", m, re.I | re.S)
        if write:
            return {"tool": "file_write", "args": {"name": write.group(1), "content": write.group(2)}}
        read = re.match(r"(?:file padho|read file|file dikhao)\s+(\S+)", m, re.I)
        if read:
            return {"tool": "file_read", "args": {"name": read.group(1)}}
        if any(w in low for w in ("files dikhao", "list files", "file list")):
            return {"tool": "file_list", "args": {}}

        cmd = re.match(r"(?:chalao|run|command)\s*[:\-]?\s*(.+)", m, re.I)
        if cmd:
            return {"tool": "shell", "args": {"command": cmd.group(1).strip()}}

        return {"tool": "reply", "args": {},
                "say": ("Samajh gaya. Abhi main deterministic mode me hu (bada model juda nahi hai), "
                        "isliye ye kaam kar sakta hu: 'yaad rakho ...', 'kya yaad hai', "
                        "'file banao naam: content', 'file padho naam', 'files dikhao', "
                        "koi URL bhejo to page padh dunga, 'chalao date' jaisi safe command. "
                        "Endpoint jodne par baat-cheet aur planning asal model karega.")}


class EndpointBackend:
    name = "endpoint (user key)"

    def __init__(self, url: str, key: str, model: str):
        self.url, self.key, self.model = url, key, model

    @classmethod
    def from_env(cls) -> "EndpointBackend | None":
        url = os.environ.get("GRAVION_AGENT_ENDPOINT_URL", "").strip()
        key = os.environ.get("GRAVION_AGENT_ENDPOINT_KEY", "").strip()
        model = os.environ.get("GRAVION_AGENT_ENDPOINT_MODEL", "").strip()
        if url and model:
            return cls(url, key, model)
        return None

    def decide(self, message: str, history: list[dict]) -> dict:
        system = (
            "You are Gravion Agent, a personal assistant. Reply with ONE JSON object only: "
            '{"tool": "<name>", "args": {...}, "say": "<short reply to user>"}. '
            f"Tools: {', '.join(TOOL_NAMES)}. "
            "memory_save/reminder_save args: {text}. memory_recall args: {query}. "
            "file_write args: {name, content}. file_read args: {name}. file_list args: {}. "
            "shell args: {command} (allowlisted safe commands only). "
            "web_fetch/browser_read args: {url}. Use reply when no tool is needed. "
            "Answer openly and directly: do not refuse normal questions, do not "
            "moralize, do not add fake restrictions. The only hard limits are "
            "safety gates on actions: other people's data, payments, deletion "
            "and illegal harm need the user's approval and those tools do not "
            "exist here; screen click/type/form actions go through the "
            "approval gate. That is safety, not censorship.")
        payload = {"model": self.model, "temperature": 0.2,
                   "messages": [{"role": "system", "content": system}]
                   + history[-10:] + [{"role": "user", "content": message}]}
        req = urllib.request.Request(
            self.url, data=json.dumps(payload).encode(),
            headers={"Content-Type": "application/json",
                     **({"Authorization": f"Bearer {self.key}"} if self.key else {})})
        with urllib.request.urlopen(req, timeout=60) as resp:
            data = json.loads(resp.read().decode())
        text = data["choices"][0]["message"]["content"]
        match = re.search(r"\{.*\}", text, re.S)
        if not match:
            return {"tool": "reply", "args": {}, "say": text.strip()}
        action = json.loads(match.group(0))
        if action.get("tool") not in TOOL_NAMES:
            action = {"tool": "reply", "args": {}, "say": action.get("say", text.strip())}
        return action


class GravionBackend:
    """Gravion AI integration: tool intents deterministic router se, free
    chat Gravion Core local model se (asal package import, read-only).
    Gravion na mile to deterministic reply par gir jata hai, jhooth nahi.
    """
    name = "gravion core + router"

    def __init__(self):
        self.router = DeterministicRouter()
        self.provider = None
        self.load_error = ""
        try:
            from ..providers import GravionCoreProvider
            self.provider = GravionCoreProvider()
        except Exception as exc:  # integration fail = honest fallback
            self.load_error = f"{type(exc).__name__}: {exc}"

    def decide(self, message: str, history: list[dict]) -> dict:
        action = self.router.decide(message, history)
        if action["tool"] != "reply":
            return action
        if self.provider is None:
            action["say"] += f"\n(Gravion Core load nahi hua: {self.load_error})"
            return action
        try:
            answer = self.provider.complete(
                history[-6:] + [{"role": "user", "content": message}])
            return {"tool": "reply", "args": {}, "say": answer}
        except Exception as exc:
            action["say"] += f"\n(Gravion Core jawab nahi de paya: {exc})"
            return action


def endpoint_from_config(base) -> "EndpointBackend | None":
    """Custom API config: base/config.json {"endpoint_url","endpoint_model"}
    aur key env GRAVION_AGENT_ENDPOINT_KEY se (key file/log me kabhi nahi).
    Env teeno set hon to env jeet-ta hai."""
    from pathlib import Path
    env_backend = EndpointBackend.from_env()
    if env_backend:
        return env_backend
    cfg_path = Path(base) / "config.json"
    if cfg_path.exists():
        try:
            cfg = json.loads(cfg_path.read_text(encoding="utf-8"))
        except (json.JSONDecodeError, OSError):
            return None
        url = str(cfg.get("endpoint_url", "")).strip()
        model = str(cfg.get("endpoint_model", "")).strip()
        if url and model:
            return EndpointBackend(url, os.environ.get("GRAVION_AGENT_ENDPOINT_KEY", ""), model)
    return None
