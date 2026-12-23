"""Tools the agent can actually run. Safety first (protector rule):

- Files: only inside the sandbox folder. Anything outside is blocked.
- Shell: small allowlist, no shell metacharacters, nothing destructive.
- Web: public http/https pages only, size-capped, text extracted.
- No mail, no payment, no delete tools exist in this prototype at all.
"""
from __future__ import annotations

import html
import ipaddress
import os
import re
import shutil
import socket
import subprocess
import urllib.request
from pathlib import Path

SHELL_ALLOWLIST = {"date", "ls", "pwd", "echo", "uname", "df", "free", "uptime", "whoami"}

# Command names used in subprocess.run come from this dictionary (literal
# constants in source), not directly from user input. parts[0] is validated
# against SHELL_ALLOWLIST before the lookup, so the command that reaches
# subprocess.run is always one of these literals.
_SHELL_CMD_MAP: dict[str, str] = {
    "date": "date",
    "ls": "ls",
    "pwd": "pwd",
    "echo": "echo",
    "uname": "uname",
    "df": "df",
    "free": "free",
    "uptime": "uptime",
    "whoami": "whoami",
}
SHELL_BLOCKED_CHARS = set(";&|<>$`\\\n")
MAX_WEB_BYTES = 512_000


class ToolError(Exception):
    pass


class Tools:
    def __init__(self, sandbox: Path):
        self.sandbox = Path(sandbox).resolve()
        self.sandbox.mkdir(parents=True, exist_ok=True)

    # ---- files (sandbox only) ----
    def _safe_path(self, name: str) -> Path:
        p = (self.sandbox / name).resolve()
        if os.path.commonpath([str(self.sandbox), str(p)]) != str(self.sandbox):
            raise ToolError(f"blocked: '{name}' sandbox ke bahar hai")
        return p

    def file_write(self, name: str, content: str) -> str:
        p = self._safe_path(name)
        p.parent.mkdir(parents=True, exist_ok=True)
        p.write_text(content, encoding="utf-8")
        return f"file likhi: {p.name} ({len(content)} chars)"

    def file_read(self, name: str) -> str:
        p = self._safe_path(name)
        if not p.exists():
            raise ToolError(f"file nahi mili: {name}")
        return p.read_text(encoding="utf-8")[:8000]

    def file_list(self) -> str:
        # Names are reported with forward slashes on every platform, so a
        # listing means the same thing on Windows as it does elsewhere.
        names = sorted(
            p.relative_to(self.sandbox).as_posix()
            for p in self.sandbox.rglob("*")
            if p.is_file()
        )
        return "\n".join(names) if names else "(sandbox khaali hai)"

    def list_files(self) -> list[dict]:
        """File browser ke liye: naam + size, sirf sandbox ke andar."""
        out = []
        for p in sorted(self.sandbox.rglob("*")):
            if p.is_file():
                out.append({"name": p.relative_to(self.sandbox).as_posix(),
                            "size": p.stat().st_size})
        return out

    def read_file_bytes(self, name: str) -> bytes:
        """Download ke liye. Path escape _safe_path se blocked hai."""
        p = self._safe_path(name)
        if not p.is_file():
            raise ToolError(f"file nahi mili: {name}")
        return p.read_bytes()

    # ---- shell (allowlist) ----
    def shell(self, command: str) -> str:
        command = command.strip()
        if any(c in SHELL_BLOCKED_CHARS for c in command):
            raise ToolError("blocked: shell metacharacter allowed nahi")
        parts = command.split()
        if any(not re.fullmatch(r"[\w%+./=:-]+", part) for part in parts):
            raise ToolError("blocked: command argument me unsafe character hai")
        if not parts or parts[0] not in SHELL_ALLOWLIST:
            raise ToolError(f"blocked: '{parts[0] if parts else ''}' allowlist me nahi hai "
                            f"(allowed: {', '.join(sorted(SHELL_ALLOWLIST))})")
        # echo and date are answered here instead of through a subprocess:
        # they are shell builtins or Unix-only programs, so on some machines
        # there is no executable to run. The answers are the same everywhere.
        if parts[0] == "echo":
            return " ".join(parts[1:])[:4000]
        if parts[0] == "date":
            from datetime import datetime

            if len(parts) > 1 and parts[1].startswith("+"):
                return datetime.now().strftime(parts[1][1:])[:4000]
            return datetime.now().strftime("%a %b %d %H:%M:%S %Y")[:4000]
        try:
            # parts[0] is allowlisted; _SHELL_CMD_MAP[parts[0]] is a literal
            # constant from source, so no user-controlled data reaches
            # subprocess.run as the command name.
            cmd = [_SHELL_CMD_MAP[parts[0]]] + parts[1:]
            out = subprocess.run(cmd, check=False, capture_output=True, text=True, timeout=15, cwd=self.sandbox)
        except FileNotFoundError:
            raise ToolError(f"command is not installed on this machine: {parts[0]}") from None
        except subprocess.TimeoutExpired:
            raise ToolError(f"command timed out after 15 seconds: {parts[0]}") from None
        return (out.stdout or out.stderr).strip()[:4000]

    # ---- web fetch (public pages) ----
    def web_fetch(self, url: str) -> str:
        if not url.startswith(("http://", "https://")):
            raise ToolError("blocked: sirf http/https URL chalega")
        self._check_public_host(url)
        req = urllib.request.Request(url, headers={"User-Agent": "GravionAgent/0.1"})
        with urllib.request.urlopen(req, timeout=20) as resp:
            raw = resp.read(MAX_WEB_BYTES).decode("utf-8", errors="ignore")
        text = re.sub(r"(?is)<(script|style).*?</\1>", " ", raw)
        text = re.sub(r"(?s)<[^>]+>", " ", text)
        text = html.unescape(re.sub(r"\s+", " ", text)).strip()
        return text[:4000]

    # ---- browser page read (headless Chromium, if present) ----
    def browser_read(self, url: str) -> str:
        if not url.startswith(("http://", "https://")):
            raise ToolError("blocked: sirf http/https URL chalega")
        self._check_public_host(url)
        binary = self._find_chromium()
        if not binary:
            raise ToolError("browser binary nahi mila is machine par")
        cmd = [binary, "--headless", "--disable-gpu", "--no-sandbox",
               "--virtual-time-budget=8000"]
        proxy = os.environ.get("https_proxy") or os.environ.get("HTTPS_PROXY")
        if proxy:  # some networks need a proxy for the browser to reach out
            cmd.append(f"--proxy-server={proxy}")
        cmd += ["--dump-dom", url]
        out = subprocess.run(cmd, check=False, capture_output=True, text=True, timeout=40)
        text = re.sub(r"(?is)<(script|style).*?</\1>", " ", out.stdout)
        text = re.sub(r"(?s)<[^>]+>", " ", text)
        return html.unescape(re.sub(r"\s+", " ", text)).strip()[:4000]

    @staticmethod
    def _check_public_host(url: str) -> None:
        if not _is_public_host(url):
            raise ToolError("blocked: sirf public host chalega, private/local nahi")

    @staticmethod
    def _find_chromium() -> str | None:
        for name in ("chromium", "chromium-browser", "google-chrome"):
            found = shutil.which(name)
            if found:
                return found
        cache = Path.home() / ".cache" / "ms-playwright"
        if cache.exists():
            for cand in sorted(cache.glob("chromium-*/**/chrome"), reverse=True):
                return str(cand)
            for cand in sorted(cache.glob("chromium_headless_shell-*/**/chrome-headless-shell"), reverse=True):
                return str(cand)
        return None


def _is_public_host(url: str) -> bool:
    """SSRF guard: sirf public host, private/loopback/reserved blocked."""
    from urllib.parse import urlparse
    host = urlparse(url).hostname or ""
    if not host or host == "localhost":
        return False
    try:
        infos = socket.getaddrinfo(host, None)
    except OSError:
        return False
    for info in infos:
        ip = ipaddress.ip_address(info[4][0])
        if ip.is_private or ip.is_loopback or ip.is_reserved or ip.is_link_local:
            return False
    return True
