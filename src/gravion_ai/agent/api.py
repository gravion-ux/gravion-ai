"""Local web UI + HTTP API — chat, tool actions, file browser, approval.

  python3 -m gravion_ai.agent.api            # http://127.0.0.1:8765
  GET  /              web UI (chat + files + actions, mobile friendly)
  POST /chat          {"message": "..."} -> {"reply": "...", "events": [...]}
  GET  /health        -> {"status": "ok", "backend": "..."}
  GET  /api/files     -> sandbox file list [{name, size}]
  GET  /api/files/<name>            -> file text (sandbox ke andar hi)
  GET  /api/files/<name>?download=1 -> download
  GET  /api/pending   -> approval ka intezaar karta action ya null
  POST /api/approve   {"id": n, "approved": true/false}
  GET  /api/actions   -> aakhri action-log entries

Default sirf localhost. Host karna ho to GRAVION_AGENT_HOST=0.0.0.0 khud
set karo — bina login ke hai, public internet par aise hi mat kholna.
Click/type/form par approval gate hai: web UI me Haa/Nahi button aata
hai, jawab na mile to timeout par action nahi hota.
"""
from __future__ import annotations

import json
import os
import threading
import time
from http.server import BaseHTTPRequestHandler, ThreadingHTTPServer
from pathlib import Path
from urllib.parse import unquote, urlparse, parse_qs

from .agent import GravionAgent
from .tools import ToolError

APPROVAL_TIMEOUT = float(os.environ.get("GRAVION_AGENT_APPROVAL_TIMEOUT", "120"))


class ApprovalManager:
    """Web UI approval: action pending rakho, button ka jawab wait karo."""

    def __init__(self, timeout: float = APPROVAL_TIMEOUT):
        self.timeout = timeout
        self._lock = threading.Lock()
        self._seq = 0
        self._pending = None
        self._event = threading.Event()
        self._result = False

    def request(self, action: dict) -> bool:
        with self._lock:
            self._seq += 1
            self._pending = {"id": self._seq, "action": action,
                             "asked_at": time.strftime("%H:%M:%S")}
            self._event = threading.Event()
            self._result = False
            pending_id = self._seq
        self._event.wait(self.timeout)
        with self._lock:
            if self._pending and self._pending["id"] == pending_id:
                self._pending = None
                return self._result
            return False

    def pending(self):
        with self._lock:
            return dict(self._pending) if self._pending else None

    def resolve(self, pending_id: int, approved: bool) -> bool:
        with self._lock:
            if not self._pending or self._pending["id"] != pending_id:
                return False
            self._result = approved
            self._event.set()
            return True


def _safe_filename(name: str) -> str:
    import re
    cleaned = re.sub(r"[^A-Za-z0-9._-]", "_", Path(name).name)
    return cleaned or "download"


approvals = ApprovalManager()
agent = GravionAgent(approve=approvals.request)

PAGE = (Path(__file__).resolve().parent / "web_ui.html").read_text(encoding="utf-8")


class Handler(BaseHTTPRequestHandler):
    def _send_json(self, code, payload):
        body = json.dumps(payload, ensure_ascii=False).encode()
        self.send_response(code)
        self.send_header("Content-Type", "application/json")
        self.send_header("Content-Length", str(len(body)))
        self.end_headers()
        self.wfile.write(body)

    def _send_bytes(self, code, body, content_type, filename=""):
        self.send_response(code)
        self.send_header("Content-Type", content_type)
        self.send_header("Content-Length", str(len(body)))
        if filename:
            self.send_header("Content-Disposition",
                             f'attachment; filename="{_safe_filename(filename)}"')
        self.end_headers()
        self.wfile.write(body)

    def do_GET(self):
        parsed = urlparse(self.path)
        path = parsed.path
        if path in ("/", "/index.html"):
            self._send_bytes(200, PAGE.encode(), "text/html; charset=utf-8")
        elif path == "/health":
            self._send_json(200, {"status": "ok", "backend": agent.backend.name})
        elif path == "/api/files":
            self._send_json(200, {"files": agent.tools.list_files()})
        elif path.startswith("/api/files/"):
            name = unquote(path[len("/api/files/"):])
            try:
                data = agent.tools.read_file_bytes(name)
            except ToolError as exc:
                self._send_json(404, {"error": str(exc)})
                return
            if parse_qs(parsed.query).get("download"):
                self._send_bytes(200, data, "application/octet-stream", name)
            else:
                self._send_json(200, {"name": name,
                                      "content": data.decode("utf-8", "replace")[:20000]})
        elif path == "/api/pending":
            self._send_json(200, {"pending": approvals.pending()})
        elif path == "/api/actions":
            entries = []
            log = agent.base / "action-log.jsonl"
            if log.exists():
                for line in log.read_text(encoding="utf-8").splitlines()[-20:]:
                    try:
                        entries.append(json.loads(line))
                    except json.JSONDecodeError:
                        pass
            self._send_json(200, {"actions": entries})
        else:
            self._send_json(404, {"error": "not found"})

    def do_POST(self):
        try:
            length = int(self.headers.get("Content-Length", 0))
            data = json.loads(self.rfile.read(length) or b"{}")
        except Exception as exc:
            self._send_json(400, {"error": f"bad json: {exc}"})
            return
        if self.path == "/chat":
            message = str(data.get("message", "")).strip()
            if not message:
                self._send_json(400, {"error": "message khaali hai"})
                return
            try:
                self._send_json(200, agent.handle_detailed(message))
            except Exception as exc:
                self._send_json(500, {"error": f"{type(exc).__name__}: {exc}"})
        elif self.path == "/api/approve":
            ok = approvals.resolve(int(data.get("id", -1)), bool(data.get("approved")))
            self._send_json(200 if ok else 404, {"resolved": ok})
        else:
            self._send_json(404, {"error": "not found"})

    def log_message(self, *args):
        pass


def main(port=None):
    host = os.environ.get("GRAVION_AGENT_HOST", "127.0.0.1")
    port = port or int(os.environ.get("GRAVION_AGENT_PORT", "8765"))
    server = ThreadingHTTPServer((host, port), Handler)
    print(f"Gravion Agent http://{host}:{port}  backend: {agent.backend.name}")
    if host not in ("127.0.0.1", "localhost"):
        print("WARNING: login nahi hai — sirf apne bharose ke network par kholo.")
    server.serve_forever()


if __name__ == "__main__":
    main()
