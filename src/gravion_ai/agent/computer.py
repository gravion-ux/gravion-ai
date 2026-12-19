"""Computer-use lane: screen dekho, element pehchano, click/type karo.

Headless VM par asal desktop screen nahi hai, isliye 'screen' abhi ek
headless browser window hai (virtual display). Element pehchan DOM /
accessibility-style list se hoti hai, image se nahi. Click aur type par
approval gate hai — bina approval ke action nahi hoga. Har action
action-log.jsonl me likha jata hai.
"""
from __future__ import annotations

import json
import subprocess
import time
from pathlib import Path

DRIVER = Path(__file__).resolve().parent / "browser_driver.mjs"


class ComputerUse:
    def __init__(self, base: Path, approve=None):
        """approve(action_dict) -> bool. Default: sab click/type deny."""
        self.base = Path(base)
        self.approve = approve or (lambda action: False)
        self.log_path = self.base / "action-log.jsonl"
        self._proc: subprocess.Popen | None = None
        self._seq = 0

    def _ensure(self) -> None:
        if self._proc is None or self._proc.poll() is not None:
            self._proc = subprocess.Popen(
                ["node", str(DRIVER)], stdin=subprocess.PIPE,
                stdout=subprocess.PIPE, text=True)

    def _call(self, cmd: str, args: dict) -> object:
        self._ensure()
        self._seq += 1
        assert self._proc and self._proc.stdin and self._proc.stdout
        self._proc.stdin.write(json.dumps({"id": self._seq, "cmd": cmd, "args": args}) + "\n")
        self._proc.stdin.flush()
        line = self._proc.stdout.readline()
        if not line:
            raise RuntimeError("browser driver band ho gaya")
        resp = json.loads(line)
        if not resp.get("ok"):
            raise RuntimeError(resp.get("error", "driver error"))
        return resp["result"]

    def _log(self, action: str, detail: dict, approved: bool | None) -> None:
        entry = {"time": time.strftime("%Y-%m-%d %H:%M:%S"), "action": action,
                 "detail": detail, "approved": approved}
        with self.log_path.open("a", encoding="utf-8") as fh:
            fh.write(json.dumps(entry, ensure_ascii=False) + "\n")

    def open(self, url: str) -> str:
        if not url.startswith(("http://", "https://", "file://")):
            raise RuntimeError("blocked: sirf http/https/file URL chalega")
        result = self._call("open", {"url": url})
        self._log("open", {"url": url}, None)
        return f"page khula: {result['title']} ({result['url']})"

    def elements(self) -> str:
        els = self._call("elements", {})
        self._log("elements", {"count": len(els)}, None)
        if not els:
            return "page par koi clickable/typeable element nahi mila."
        lines = [f"[{e['index']}] {e['tag']}{('/' + e['type']) if e['type'] else ''} "
                 f"id={e['id'] or '-'} '{e['text']}' @({e['x']},{e['y']})"
                 for e in els if e["visible"]]
        return "\n".join(lines) or "koi visible element nahi."

    def screenshot(self, name: str = "screen.png") -> str:
        import re as _re
        safe = _re.sub(r"[^A-Za-z0-9._-]", "_", Path(name).name) or "screen.png"
        path = self.base / "sandbox" / safe
        path.parent.mkdir(parents=True, exist_ok=True)
        result = self._call("screenshot", {"path": str(path)})
        self._log("screenshot", {"path": str(path)}, None)
        return f"screenshot liya: {path.name} ({result['bytes']} bytes)"

    def click(self, text: str = "", selector: str = "") -> str:
        action = {"action": "click", "text": text, "selector": selector}
        if not self.approve(action):
            self._log("click", action, False)
            return "approval nahi mila, click nahi kiya."
        result = self._call("click", {"text": text, "selector": selector})
        self._log("click", {**action, **result}, True)
        return f"click hua: '{result['clicked']}' @({result['x']},{result['y']}), ab URL {result['url']}"

    def type_text(self, selector: str, text: str) -> str:
        action = {"action": "type", "selector": selector, "text": text}
        if not self.approve(action):
            self._log("type", action, False)
            return "approval nahi mila, type nahi kiya."
        result = self._call("type", {"selector": selector, "text": text})
        self._log("type", action, True)
        return f"type hua, field value ab: {result['value']}"

    def summary(self) -> str:
        """Khule page ka summary: title, URL, text ki shuruaat, links."""
        r = self._call("summary", {})
        self._log("summary", {"url": r["url"]}, None)
        lines = [f"title: {r['title']}", f"url: {r['url']}", "",
                 r["text"][:1200]]
        if r["links"]:
            lines.append("\nlinks:")
            lines += [f"- {l['text'] or '(bina naam)'} -> {l['href']}"
                      for l in r["links"][:20]]
        return "\n".join(lines)

    def follow_link(self, text: str) -> str:
        """Page par dikhai dene wale link ko follow karo (naam se)."""
        action = {"action": "follow_link", "text": text}
        if not self.approve(action):
            self._log("follow_link", action, False)
            return "approval nahi mila, link follow nahi kiya."
        result = self._call("follow", {"text": text})
        self._log("follow_link", {**action, **result}, True)
        return f"link khula: {result['title']} ({result['url']})"

    def fill_form(self, fields: dict, submit: str = "") -> str:
        """Form bharo ek approval ke saath. fields: {selector: value}.
        submit selector diya ho to wahi approval submit click ko bhi cover
        karta hai — alag se bina bataye submit nahi hota."""
        if not fields:
            return "form fields khaali hain, kuch nahi bhara."
        action = {"action": "fill_form", "fields": fields, "submit": submit}
        if not self.approve(action):
            self._log("fill_form", action, False)
            return "approval nahi mila, form nahi bhara."
        result = self._call("fill", {"fields": fields, "submit": submit})
        self._log("fill_form", {**action, "filled": result["filled"]}, True)
        msg = f"form bhara: {', '.join(result['filled'])}"
        if submit:
            msg += f"; submit hua, ab URL {result['url']}"
        return msg

    def close(self) -> None:
        if self._proc and self._proc.poll() is None:
            try:
                self._call("close", {})
            except Exception:
                self._proc.kill()
            self._proc = None
