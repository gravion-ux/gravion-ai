"""Extra Gravion Agent tests: router intents, endpoint backend, API, CLI."""
import io
import json
import os
import tempfile
import threading
import unittest
import urllib.request
from http.server import HTTPServer
from pathlib import Path
from unittest import mock

from gravion_ai.agent import GravionAgent
from gravion_ai.agent.backends import (
    DeterministicRouter,
    EndpointBackend,
    GravionBackend,
    endpoint_from_config,
)
from gravion_ai.agent.memory import Memory
from gravion_ai.agent.tools import ToolError, Tools, _is_public_host


class RouterScreenIntentsTest(unittest.TestCase):
    def setUp(self):
        self.router = DeterministicRouter()

    def test_screen_intents(self):
        r = self.router
        self.assertEqual(r.decide("screen par kholo https://example.com", [])["tool"], "screen_open")
        self.assertEqual(r.decide("screen par kya hai", [])["tool"], "screen_elements")
        self.assertEqual(r.decide("screenshot lo", [])["tool"], "screen_screenshot")
        self.assertEqual(r.decide("click karo Submit", [])["args"]["text"], "Submit")
        a = r.decide("type karo #name: Priyanshu", [])
        self.assertEqual((a["tool"], a["args"]["selector"]), ("screen_type", "#name"))
        self.assertEqual(r.decide("page summary dikhao", [])["tool"], "screen_summary")
        self.assertEqual(r.decide("link kholo Docs", [])["tool"], "screen_follow")
        a = r.decide("form bharo #name=Priyanshu, submit=#go", [])
        self.assertEqual(a["tool"], "screen_fill")
        self.assertEqual(a["args"], {"fields": {"#name": "Priyanshu"}, "submit": "#go"})
        self.assertEqual(r.decide("browser me kholo https://example.com", [])["tool"], "browser_read")
        self.assertEqual(r.decide("note karo kal ka plan", [])["tool"], "memory_save")
        self.assertEqual(r.decide("notes dikhao", [])["tool"], "memory_recall")
        self.assertEqual(r.decide("list files", [])["tool"], "file_list")


class FakeResponse:
    def __init__(self, payload):
        self._data = json.dumps(payload).encode()

    def read(self):
        return self._data

    def __enter__(self):
        return self

    def __exit__(self, *a):
        return False


class EndpointBackendTest(unittest.TestCase):
    def _backend(self, content):
        backend = EndpointBackend("https://example.com/v1/chat", "k", "m")
        payload = {"choices": [{"message": {"content": content}}]}
        return backend, mock.patch(
            "gravion_ai.agent.backends.urllib.request.urlopen",
            return_value=FakeResponse(payload))

    def test_json_action(self):
        backend, patcher = self._backend('{"tool": "file_list", "args": {}, "say": "ye lo"}')
        with patcher:
            self.assertEqual(backend.decide("files", [])["tool"], "file_list")

    def test_plain_text_reply(self):
        backend, patcher = self._backend("namaste dost")
        with patcher:
            a = backend.decide("hi", [])
        self.assertEqual((a["tool"], a["say"]), ("reply", "namaste dost"))

    def test_unknown_tool_becomes_reply(self):
        backend, patcher = self._backend('{"tool": "delete_all", "args": {}, "say": "nahi"}')
        with patcher:
            self.assertEqual(backend.decide("x", [])["tool"], "reply")

    def test_from_env(self):
        env = {"GRAVION_AGENT_ENDPOINT_URL": "https://example.com/v1",
               "GRAVION_AGENT_ENDPOINT_KEY": "k",
               "GRAVION_AGENT_ENDPOINT_MODEL": "m"}
        with mock.patch.dict(os.environ, env):
            self.assertIsNotNone(EndpointBackend.from_env())
            self.assertIsNotNone(endpoint_from_config(Path("/nonexistent")))
        with mock.patch.dict(os.environ, {}, clear=True):
            self.assertIsNone(EndpointBackend.from_env())
            self.assertIsNone(endpoint_from_config(Path("/nonexistent")))

    def test_config_bad_json_and_missing_fields(self):
        with tempfile.TemporaryDirectory() as d:
            Path(d, "config.json").write_text("{bad json")
            with mock.patch.dict(os.environ, {}, clear=True):
                self.assertIsNone(endpoint_from_config(Path(d)))
            Path(d, "config.json").write_text('{"endpoint_url": "https://x"}')
            with mock.patch.dict(os.environ, {}, clear=True):
                self.assertIsNone(endpoint_from_config(Path(d)))


class GravionBackendFallbackTest(unittest.TestCase):
    def test_provider_missing_honest_fallback(self):
        backend = GravionBackend.__new__(GravionBackend)
        backend.router = DeterministicRouter()
        backend.provider = None
        backend.load_error = "test error"
        a = backend.decide("namaste", [])
        self.assertIn("load nahi hua", a["say"])

    def test_provider_exception_honest_fallback(self):
        backend = GravionBackend.__new__(GravionBackend)
        backend.router = DeterministicRouter()
        backend.load_error = ""
        backend.provider = mock.Mock()
        backend.provider.complete.side_effect = RuntimeError("boom")
        a = backend.decide("namaste", [])
        self.assertIn("jawab nahi de paya", a["say"])


class ScriptedBackend:
    name = "scripted"

    def __init__(self, actions):
        self.actions = list(actions)

    def decide(self, message, history):
        return self.actions.pop(0)


class AgentRunToolsTest(unittest.TestCase):
    def test_all_tool_dispatch(self):
        with tempfile.TemporaryDirectory() as d:
            page = Path(d) / "p.html"
            page.write_text("<a href='https://example.com'>Docs</a>"
                            "<input id=name><button id=go>Go</button>")
            actions = [
                {"tool": "reminder_save", "args": {"text": "kal 9 baje"}},
                {"tool": "memory_recall", "args": {"query": "zzzqqq"}},
                {"tool": "file_list", "args": {}},
                {"tool": "shell", "args": {"command": "echo hello"}},
                {"tool": "screen_open", "args": {"url": "file://" + str(page)}},
                {"tool": "screen_elements", "args": {}},
                {"tool": "screen_summary", "args": {}},
                {"tool": "screen_screenshot", "args": {"name": "s.png"}},
                {"tool": "screen_type", "args": {"selector": "#name", "text": "Priyanshu"}},
                {"tool": "screen_click", "args": {"selector": "#go"}},
                {"tool": "screen_fill", "args": {"fields": {"#name": "P"}, "submit": ""}},
                {"tool": "unknown_tool", "args": {}},
                {"tool": "reply", "args": {}, "say": "theek hai"},
            ]
            agent = GravionAgent(base=Path(d), backend=ScriptedBackend(actions),
                                 approve=lambda a: True)
            # CI runners par chrome/node pakka nahi hota — driver mock karo,
            # asal browser test test_agent_integration me hai.
            fake = {
                "open": {"title": "Demo", "url": "file:///p.html"},
                "elements": [{"index": 0, "tag": "button", "type": "", "id": "go",
                              "text": "Go", "x": 1, "y": 2, "visible": True}],
                "summary": {"title": "Demo", "url": "file:///p.html",
                            "text": "hello", "links": []},
                "screenshot": {"bytes": 123},
                "type": {"value": "Priyanshu"},
                "click": {"clicked": "Go", "x": 1, "y": 2, "url": "file:///p.html"},
                "fill": {"filled": ["#name"], "url": "file:///p.html"},
            }
            agent.computer._call = lambda cmd, args: fake[cmd]
            replies = [agent.handle(f"msg {i}") for i in range(len(actions))]
            self.assertIn("reminder note", replies[0])
            self.assertIn("kuch yaad nahi", replies[1])
            self.assertIn("hello", replies[3])
            self.assertIn("page khula", replies[4])
            self.assertIn("screenshot liya", replies[7])
            self.assertIn("unknown tool", replies[11])
            self.assertEqual(replies[12], "theek hai")
            self.assertEqual(agent.last_events, [])

    def test_tool_exception_reported(self):
        class Boom:
            name = "boom"

            def decide(self, message, history):
                return {"tool": "file_read", "args": {"name": None}}

        with tempfile.TemporaryDirectory() as d:
            agent = GravionAgent(base=Path(d), backend=Boom())
            self.assertIn("tool fail hua", agent.handle("x"))


class ToolsExtraTest(unittest.TestCase):
    def setUp(self):
        self.tmp = tempfile.TemporaryDirectory()
        self.tools = Tools(Path(self.tmp.name) / "sandbox")

    def tearDown(self):
        self.tmp.cleanup()

    def test_list_and_download(self):
        self.tools.file_write("sub/a.txt", "data")
        files = self.tools.list_files()
        self.assertEqual(files[0]["name"], "sub/a.txt")
        self.assertEqual(self.tools.read_file_bytes("sub/a.txt"), b"data")
        with self.assertRaises(ToolError):
            self.tools.read_file_bytes("missing.txt")
        with self.assertRaises(ToolError):
            self.tools.file_read("missing.txt")

    def test_shell_blocked_args(self):
        with self.assertRaises(ToolError):
            self.tools.shell("echo 'hi there'")
        with self.assertRaises(ToolError):
            self.tools.shell("")

    def test_web_fetch_mocked(self):
        html_doc = b"<html><script>x</script><body>Hello <b>world</b></body></html>"
        with mock.patch("gravion_ai.agent.tools._is_public_host", return_value=True), \
                mock.patch("gravion_ai.agent.tools.urllib.request.urlopen",
                           return_value=FakeResponseRaw(html_doc)):
            self.assertEqual(self.tools.web_fetch("https://example.com"), "Hello world")

    def test_browser_read_mocked(self):
        out = mock.Mock(stdout="<html><body>Page text</body></html>")
        with mock.patch("gravion_ai.agent.tools._is_public_host", return_value=True), \
                mock.patch.object(Tools, "_find_chromium", return_value="/bin/chrome"), \
                mock.patch("gravion_ai.agent.tools.subprocess.run", return_value=out):
            self.assertEqual(self.tools.browser_read("https://example.com"), "Page text")

    def test_browser_read_no_binary(self):
        with mock.patch("gravion_ai.agent.tools._is_public_host", return_value=True), \
                mock.patch.object(Tools, "_find_chromium", return_value=None):
            with self.assertRaises(ToolError):
                self.tools.browser_read("https://example.com")

    def test_public_host_guard(self):
        self.assertFalse(_is_public_host("http://localhost/x"))
        self.assertFalse(_is_public_host("http://127.0.0.1/x"))
        self.assertFalse(_is_public_host("http:///nohost"))
        self.assertFalse(_is_public_host("https://nonexistent.invalid.example.zzz/"))


class FakeResponseRaw:
    def __init__(self, data):
        self._data = data

    def read(self, n=-1):
        return self._data

    def __enter__(self):
        return self

    def __exit__(self, *a):
        return False


class MemoryCorruptTest(unittest.TestCase):
    def test_corrupt_file_starts_empty(self):
        with tempfile.TemporaryDirectory() as d:
            p = Path(d) / "m.json"
            p.write_text("{corrupt")
            self.assertEqual(Memory(p).recall(), [])


class ApprovalManagerTest(unittest.TestCase):
    def test_resolve_flow(self):
        from gravion_ai.agent.api import ApprovalManager
        mgr = ApprovalManager(timeout=5)
        result = {}
        t = threading.Thread(
            target=lambda: result.update(ok=mgr.request({"action": "click"})))
        t.start()
        for _ in range(100):
            pending = mgr.pending()
            if pending:
                break
            threading.Event().wait(0.02)
        self.assertIsNotNone(pending)
        self.assertFalse(mgr.resolve(9999, True))
        self.assertTrue(mgr.resolve(pending["id"], True))
        t.join(5)
        self.assertTrue(result["ok"])
        self.assertIsNone(mgr.pending())

    def test_timeout_denies(self):
        from gravion_ai.agent.api import ApprovalManager
        mgr = ApprovalManager(timeout=0.05)
        self.assertFalse(mgr.request({"action": "click"}))


class HttpApiExtraTest(unittest.TestCase):
    def test_all_endpoints(self):
        import gravion_ai.agent.api as api
        with tempfile.TemporaryDirectory() as d:
            api.agent = GravionAgent(base=Path(d), backend=DeterministicRouter())
            api.agent.tools.file_write("note.txt", "hello file")
            (Path(d) / "action-log.jsonl").write_text(
                '{"action": "click"}\nnot json\n')
            server = HTTPServer(("127.0.0.1", 0), api.Handler)
            port = server.server_address[1]
            threading.Thread(target=server.serve_forever, daemon=True).start()
            base = f"http://127.0.0.1:{port}"
            try:
                with urllib.request.urlopen(base + "/", timeout=10) as r:
                    self.assertIn(b"<html", r.read().lower())
                with urllib.request.urlopen(base + "/api/files", timeout=10) as r:
                    self.assertEqual(json.loads(r.read())["files"][0]["name"], "note.txt")
                with urllib.request.urlopen(base + "/api/files/note.txt", timeout=10) as r:
                    self.assertEqual(json.loads(r.read())["content"], "hello file")
                with urllib.request.urlopen(
                        base + "/api/files/note.txt?download=1", timeout=10) as r:
                    self.assertEqual(r.read(), b"hello file")
                    self.assertIn("note.txt", r.headers["Content-Disposition"])
                with urllib.request.urlopen(base + "/api/pending", timeout=10) as r:
                    self.assertIn("pending", json.loads(r.read()))
                with urllib.request.urlopen(base + "/api/actions", timeout=10) as r:
                    self.assertEqual(len(json.loads(r.read())["actions"]), 1)
                for path, data, code in [
                        ("/api/files/missing.txt", None, 404),
                        ("/nope", None, 404),
                        ("/chat", {"message": ""}, 400),
                        ("/api/approve", {"id": 9999, "approved": True}, 404),
                        ("/nope", {"x": 1}, 404)]:
                    req = urllib.request.Request(
                        base + path,
                        data=json.dumps(data).encode() if data is not None else None,
                        headers={"Content-Type": "application/json"},
                        method="POST" if data is not None else "GET")
                    try:
                        urllib.request.urlopen(req, timeout=10)
                        self.fail(f"{path} par {code} expected tha")
                    except urllib.error.HTTPError as exc:
                        self.assertEqual(exc.code, code)
                req = urllib.request.Request(
                    base + "/chat", data=b"{bad",
                    headers={"Content-Type": "application/json"})
                try:
                    urllib.request.urlopen(req, timeout=10)
                    self.fail("bad json par 400 expected tha")
                except urllib.error.HTTPError as exc:
                    self.assertEqual(exc.code, 400)
            finally:
                server.shutdown()


class CliTest(unittest.TestCase):
    def test_one_shot_and_approve(self):
        from gravion_ai.agent import cli
        fake_agent = mock.Mock()
        fake_agent.backend.name = "fake"
        fake_agent.handle.return_value = "jawab"
        with mock.patch.object(cli, "GravionAgent", return_value=fake_agent), \
                mock.patch.object(cli.sys, "argv", ["cli", "namaste"]), \
                mock.patch("sys.stdout", new_callable=io.StringIO) as out:
            cli.main()
        self.assertIn("jawab", out.getvalue())
        with mock.patch("builtins.input", return_value="haa"):
            self.assertTrue(cli._approve({"action": "click"}))
        with mock.patch("builtins.input", return_value="nahi"):
            self.assertFalse(cli._approve({"action": "click"}))

    def test_interactive_exit(self):
        from gravion_ai.agent import cli
        fake_agent = mock.Mock()
        fake_agent.backend.name = "fake"
        fake_agent.handle.return_value = "jawab"
        with mock.patch.object(cli, "GravionAgent", return_value=fake_agent), \
                mock.patch.object(cli.sys, "argv", ["cli"]), \
                mock.patch("builtins.input", side_effect=["namaste", "exit"]), \
                mock.patch("sys.stdout", new_callable=io.StringIO) as out:
            cli.main()
        self.assertIn("jawab", out.getvalue())


class ComputerDeniedTest(unittest.TestCase):
    def test_denied_actions(self):
        from gravion_ai.agent.computer import ComputerUse
        with tempfile.TemporaryDirectory() as d:
            cu = ComputerUse(Path(d))  # default deny
            self.assertIn("approval nahi mila", cu.type_text("#x", "y"))
            self.assertIn("approval nahi mila", cu.follow_link("Docs"))
            self.assertIn("approval nahi mila", cu.fill_form({"#x": "y"}))
            self.assertIn("khaali", cu.fill_form({}))
            with self.assertRaises(RuntimeError):
                cu.open("ftp://example.com")
            cu.close()


if __name__ == "__main__":
    unittest.main()
