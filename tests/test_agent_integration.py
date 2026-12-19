"""Gravion Agent integration tests: tools, safety gates, API."""
import sys
import tempfile
import unittest
from pathlib import Path

from gravion_ai.agent import GravionAgent
from gravion_ai.agent.backends import DeterministicRouter
from gravion_ai.agent.memory import Memory
from gravion_ai.agent.tools import ToolError, Tools


class MemoryTest(unittest.TestCase):
    def test_save_recall_search(self):
        with tempfile.TemporaryDirectory() as d:
            mem = Memory(Path(d) / "m.json")
            mem.save("Sanchit ki call dopahar me hai")
            mem.save("reel shaam ko", kind="reminder")
            self.assertEqual(len(mem.recall()), 2)
            self.assertEqual(len(mem.recall("call")), 1)
            self.assertEqual(len(mem.reminders()), 1)
            # disk se dobara load
            self.assertEqual(len(Memory(Path(d) / "m.json").recall()), 2)


class ToolsTest(unittest.TestCase):
    def setUp(self):
        self.tmp = tempfile.TemporaryDirectory()
        self.tools = Tools(Path(self.tmp.name) / "sandbox")

    def tearDown(self):
        self.tmp.cleanup()

    def test_file_write_read_list(self):
        self.tools.file_write("a.txt", "hello")
        self.assertEqual(self.tools.file_read("a.txt"), "hello")
        self.assertIn("a.txt", self.tools.file_list())

    def test_file_outside_sandbox_blocked(self):
        with self.assertRaises(ToolError):
            self.tools.file_write("../escape.txt", "x")
        with self.assertRaises(ToolError):
            self.tools.file_read("/etc/passwd")

    def test_shell_allowlist(self):
        self.assertIn("20", self.tools.shell("date +%Y"))
        with self.assertRaises(ToolError):
            self.tools.shell("rm -rf /")
        with self.assertRaises(ToolError):
            self.tools.shell("date; whoami")
        with self.assertRaises(ToolError):
            self.tools.shell("curl https://example.com")

    def test_web_fetch_rejects_non_http(self):
        with self.assertRaises(ToolError):
            self.tools.web_fetch("file:///etc/passwd")

    def test_web_fetch_blocks_private_host(self):
        with self.assertRaises(ToolError):
            self.tools.web_fetch("http://127.0.0.1:8765/health")

    def test_browser_read_rejects_non_http(self):
        with self.assertRaises(ToolError):
            self.tools.browser_read("file:///etc/passwd")


class RouterTest(unittest.TestCase):
    def setUp(self):
        self.router = DeterministicRouter()

    def test_intents(self):
        self.assertEqual(self.router.decide("yaad rakho kal call hai", [])["tool"], "memory_save")
        self.assertEqual(self.router.decide("kya yaad hai call", [])["tool"], "memory_recall")
        self.assertEqual(self.router.decide("reminder kal 9 baje", [])["tool"], "reminder_save")
        self.assertEqual(self.router.decide("file banao a.txt: hi", [])["tool"], "file_write")
        self.assertEqual(self.router.decide("file padho a.txt", [])["tool"], "file_read")
        self.assertEqual(self.router.decide("files dikhao", [])["tool"], "file_list")
        self.assertEqual(self.router.decide("chalao date", [])["tool"], "shell")
        self.assertEqual(self.router.decide("https://example.com", [])["tool"], "web_fetch")
        self.assertEqual(self.router.decide("namaste", [])["tool"], "reply")


class AgentLoopTest(unittest.TestCase):
    def test_full_loop(self):
        with tempfile.TemporaryDirectory() as d:
            agent = GravionAgent(base=Path(d), backend=DeterministicRouter())
            self.assertIn("yaad rakh liya", agent.handle("yaad rakho kal call hai"))
            self.assertIn("kal call hai", agent.handle("kya yaad hai call"))
            self.assertIn("file likhi", agent.handle("file banao plan.txt: subah mail"))
            self.assertIn("subah mail", agent.handle("file padho plan.txt"))
            self.assertIn("blocked", agent.handle("chalao rm -rf /"))
            self.assertIn("blocked", agent.handle("file padho ../secret.txt"))


if __name__ == "__main__":
    unittest.main()


class ComputerUseTest(unittest.TestCase):
    def test_approval_gate_and_click_type(self):
        from gravion_ai.agent.computer import ComputerUse
        page = Path(tempfile.mkdtemp()) / "demo-page.html"
        page.write_text("<input id=name><button>Namaste bolo</button>")
        with tempfile.TemporaryDirectory() as d:
            denied = ComputerUse(Path(d))  # default approve = deny
            self.assertIn("approval nahi mila", denied.click(text="Namaste bolo"))
            denied.close()

            cu = ComputerUse(Path(d), approve=lambda a: True)
            try:
                try:
                    opened = cu.open("file://" + str(page))
                except RuntimeError as exc:
                    # CI runner par chrome/node na ho to ye environment test
                    # skip hai; local machine par asal browser se chalta hai.
                    self.skipTest(f"browser driver unavailable: {exc}")
                self.assertIn("page khula", opened)
                self.assertIn("Namaste bolo", cu.elements())
                self.assertIn("Priyanshu", cu.type_text("#name", "Priyanshu"))
                self.assertIn("click hua", cu.click(text="Namaste bolo"))
                self.assertIn("screenshot liya", cu.screenshot())
            finally:
                cu.close()
            log = (Path(d) / "action-log.jsonl").read_text()
            self.assertIn('"action": "click"', log)


class GravionIntegrationTest(unittest.TestCase):
    def test_gravion_backend_chat_and_tools(self):
        from gravion_ai.agent.backends import GravionBackend
        backend = GravionBackend()
        if backend.provider is None:
            self.skipTest(f"Gravion Core load nahi hua: {backend.load_error}")
        action = backend.decide("What is Gravion AI?", [])
        self.assertEqual(action["tool"], "reply")
        self.assertIn("Gravion", action["say"])
        self.assertEqual(backend.decide("yaad rakho kal call hai", [])["tool"], "memory_save")


class CustomApiConfigTest(unittest.TestCase):
    def test_config_file_endpoint_key_from_env(self):
        import os
        from gravion_ai.agent.backends import endpoint_from_config
        with tempfile.TemporaryDirectory() as d:
            Path(d, "config.json").write_text(
                '{"endpoint_url": "https://example.com/v1/chat/completions",'
                ' "endpoint_model": "my-model"}')
            os.environ["GRAVION_AGENT_ENDPOINT_KEY"] = "test-key-not-real"
            try:
                backend = endpoint_from_config(Path(d))
            finally:
                del os.environ["GRAVION_AGENT_ENDPOINT_KEY"]
            self.assertIsNotNone(backend)
            self.assertEqual(backend.model, "my-model")
            self.assertEqual(backend.key, "test-key-not-real")


class HttpApiTest(unittest.TestCase):
    def test_health_and_chat(self):
        import json as _json
        import threading
        import urllib.request
        from http.server import HTTPServer
        import gravion_ai.agent.api as api
        with tempfile.TemporaryDirectory() as d:
            api.agent = GravionAgent(base=Path(d), backend=DeterministicRouter())
            server = HTTPServer(("127.0.0.1", 0), api.Handler)
            port = server.server_address[1]
            thread = threading.Thread(target=server.serve_forever, daemon=True)
            thread.start()
            try:
                with urllib.request.urlopen(f"http://127.0.0.1:{port}/health", timeout=10) as r:
                    self.assertEqual(_json.loads(r.read())["status"], "ok")
                req = urllib.request.Request(
                    f"http://127.0.0.1:{port}/chat",
                    data=_json.dumps({"message": "yaad rakho kal call hai"}).encode(),
                    headers={"Content-Type": "application/json"})
                with urllib.request.urlopen(req, timeout=10) as r:
                    self.assertIn("yaad rakh liya", _json.loads(r.read())["reply"])
            finally:
                server.shutdown()
