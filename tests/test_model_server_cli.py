"""Mock-server tests for model_server_cli.py.

No real manager/llama-server needed: a ThreadingHTTPServer stands in and
records what the CLI sent. Run with:  python -m unittest discover -s tests
(needs only `requests`, like the CLI itself.)
"""

import importlib.util
import json
import os
import subprocess
import sys
import tempfile
import threading
import time
import unittest
from http.server import BaseHTTPRequestHandler, ThreadingHTTPServer
from pathlib import Path

ROOT = Path(__file__).resolve().parent.parent
SCRIPT = ROOT / "model_server_cli.py"
BOGUS = "http://127.0.0.1:18199"  # nothing listens there; refused fast


class _Handler(BaseHTTPRequestHandler):
    routes = {}   # path -> (status, payload, delay_seconds)
    hits = []     # "GET /models" style request lines
    posts = []    # (path, headers, parsed_json_body)

    def log_message(self, *args):
        pass

    def _reply(self, path, payload, delay):
        if delay:
            time.sleep(delay)
        body = json.dumps(payload).encode()
        self.send_response(200)
        self.send_header("Content-Type", "application/json")
        self.end_headers()
        self.wfile.write(body)

    def do_GET(self):
        type(self).hits.append(f"GET {self.path}")
        status, payload, delay = type(self).routes.get(
            self.path.split("?")[0], (404, {"detail": "not mocked"}, 0))
        self._reply(self.path, payload, delay)

    def do_POST(self):
        raw = self.rfile.read(int(self.headers.get("Content-Length", 0)) or 0)
        try:
            body = json.loads(raw or b"{}")
        except ValueError:
            body = {}
        type(self).hits.append(f"POST {self.path}")
        type(self).posts.append((self.path, dict(self.headers), body))
        status, payload, delay = type(self).routes.get(
            self.path.split("?")[0], (404, {"detail": "not mocked"}, 0))
        self._reply(self.path, payload, delay)


class _QuietServer(ThreadingHTTPServer):
    daemon_threads = True

    def handle_error(self, request, client_address):
        # Clients that time out close the socket; the delayed mock reply
        # then raises BrokenPipe in its thread. Expected, not a failure.
        import sys as _sys
        if _sys.exc_info()[0] in (BrokenPipeError, ConnectionResetError):
            return
        super().handle_error(request, client_address)


class CliTestCase(unittest.TestCase):
    @classmethod
    def setUpClass(cls):
        cls.handler = _Handler
        cls.server = _QuietServer(("127.0.0.1", 0), _Handler)
        cls.base = f"http://127.0.0.1:{cls.server.server_address[1]}"
        cls.thread = threading.Thread(target=cls.server.serve_forever, daemon=True)
        cls.thread.start()

    @classmethod
    def tearDownClass(cls):
        cls.server.shutdown()

    def setUp(self):
        self.handler.routes = {}
        self.handler.hits = []
        self.handler.posts = []
        self.tmp = tempfile.TemporaryDirectory()
        self.state_file = os.path.join(self.tmp.name, "state.json")

    def tearDown(self):
        self.tmp.cleanup()

    def run_cli(self, *args, env=None):
        environ = {k: v for k, v in os.environ.items()
                   if not k.startswith("MODEL_SERVER") and k != "LLAMAPORT_ENV_FILE"}
        environ["MODEL_SERVER_STATE_FILE"] = self.state_file
        if env:
            environ.update(env)
        return subprocess.run(
            [sys.executable, str(SCRIPT), *args],
            capture_output=True, text=True, timeout=20,
            env=environ, cwd=self.tmp.name)

    def mock_models(self, **extra):
        payload = {"running": {}, "available": {"ornith": {"description": "d"}}}
        payload.update(extra)
        self.handler.routes["/models"] = (200, payload, 0)

    def write_state(self, state):
        Path(self.state_file).write_text(json.dumps(state), encoding="utf-8")


class TestFlagPlacement(CliTestCase):
    def test_server_after_subcommand(self):
        self.mock_models()
        r = self.run_cli("status", "--server", self.base)
        self.assertEqual(r.returncode, 0, r.stderr)
        self.assertEqual(self.handler.hits, ["GET /models"])

    def test_server_before_subcommand(self):
        self.mock_models()
        r = self.run_cli("--server", self.base, "status")
        self.assertEqual(r.returncode, 0, r.stderr)
        self.assertEqual(self.handler.hits, ["GET /models"])

    def test_after_subcommand_wins_when_both_given(self):
        self.mock_models()
        r = self.run_cli("--server", BOGUS, "status", "--server", self.base)
        self.assertEqual(r.returncode, 0, r.stderr)
        self.handler.hits.clear()
        r = self.run_cli("--server", self.base, "status", "--server", BOGUS)
        self.assertNotEqual(r.returncode, 0)
        self.assertEqual(self.handler.hits, [])

    def test_timeout_before_subcommand(self):
        # Slow /models + --timeout 1 placed before the subcommand: the CLI
        # must time out (proving the flag was honoured, not reset to None).
        self.handler.routes["/models"] = (200, {"running": {}, "available": {}}, 3)
        r = self.run_cli("--timeout", "1", "status", "--server", self.base)
        self.assertNotEqual(r.returncode, 0)
        self.assertEqual(self.handler.hits, ["GET /models"])


class TestEnvResolution(CliTestCase):
    def test_model_server_url_env_var(self):
        self.mock_models()
        r = self.run_cli("status", env={"MODEL_SERVER_URL": self.base})
        self.assertEqual(r.returncode, 0, r.stderr)
        self.assertEqual(self.handler.hits, ["GET /models"])

    def test_dotenv_in_cwd(self):
        self.mock_models()
        Path(self.tmp.name, ".env").write_text(
            f"MODEL_SERVER_URL={self.base}\n", encoding="utf-8")
        r = self.run_cli("status")
        self.assertEqual(r.returncode, 0, r.stderr)
        self.assertEqual(self.handler.hits, ["GET /models"])

    def test_real_env_beats_dotenv(self):
        self.mock_models()
        Path(self.tmp.name, ".env").write_text(
            f"MODEL_SERVER_URL={BOGUS}\n", encoding="utf-8")
        r = self.run_cli("status", env={"MODEL_SERVER_URL": self.base})
        self.assertEqual(r.returncode, 0, r.stderr)
        self.assertEqual(self.handler.hits, ["GET /models"])

    def test_flag_beats_env(self):
        self.mock_models()
        r = self.run_cli("--server", self.base, "status",
                         env={"MODEL_SERVER_URL": BOGUS})
        self.assertEqual(r.returncode, 0, r.stderr)
        self.assertEqual(self.handler.hits, ["GET /models"])


class TestTimeouts(CliTestCase):
    def test_per_command_defaults_cover_server_waits(self):
        # Server waits up to 1800s for llama-server health (main.py);
        # launch/chat defaults must not undercut that.
        spec = importlib.util.spec_from_file_location("cli", SCRIPT)
        module = importlib.util.module_from_spec(spec)
        spec.loader.exec_module(module)
        self.assertGreaterEqual(module.LAUNCH_TIMEOUT_SECONDS, 1800)
        self.assertEqual(module.CHAT_TIMEOUT_SECONDS, 1800)
        self.assertEqual(module.DEFAULT_TIMEOUT_SECONDS, 120)

    def test_launch_timeout_is_friendly(self):
        self.handler.routes["/launch"] = (200, {"status": "running"}, 3)
        r = self.run_cli("launch", "--model", "ornith",
                         "--server", self.base, "--timeout", "1")
        self.assertEqual(r.returncode, 1)
        self.assertIn("timed out", r.stdout)
        self.assertIn("still be loading", r.stdout)
        self.assertNotIn("Traceback", r.stderr)


class TestStatusFieldNotes(CliTestCase):
    def test_top_level_field_notes_printed(self):
        self.mock_models(field_notes={"ctx": "default context window"})
        r = self.run_cli("status", "--server", self.base)
        self.assertEqual(r.returncode, 0, r.stderr)
        self.assertIn("[field_notes]", r.stdout)
        self.assertIn("default context window", r.stdout)


class TestLaunchCanonical(CliTestCase):
    def test_server_values_saved_not_flag_values(self):
        self.handler.routes["/launch"] = (200, {
            "status": "running", "model": "ornith", "port": 8200,
            "ip": "203.0.113.7", "secret": "server-secret", "ctx": 4096,
            "cache_type_k": "q8_0", "cache_type_v": None,
            "api_base": "http://203.0.113.7:8181/v1",
            "openai_usage": {"base_url": "http://203.0.113.7:8181/v1"},
        }, 0)
        r = self.run_cli("launch", "--model", "ornith", "--gpu-layers", "33",
                         "--secret", "bogus-flag-secret", "--server", self.base)
        self.assertEqual(r.returncode, 0, r.stderr)
        self.assertEqual(self.handler.posts[0][2],
                         {"model": "ornith", "gpu_layers": 33})
        entry = json.loads(Path(self.state_file).read_text())["ornith"]
        self.assertEqual(entry["secret"], "server-secret")
        self.assertEqual(entry["endpoint"], "http://203.0.113.7:8181/v1")
        self.assertEqual(entry["ctx"], 4096)
        self.assertEqual(entry["ctk"], "q8_0")
        self.assertEqual(entry["server"], self.base)
        self.assertIn("http://203.0.113.7:8200/v1", r.stdout)


class TestEndpointEnv(CliTestCase):
    def test_llamaport_vars_both_shells(self):
        self.write_state({"ornith": {"secret": "sekret",
                                     "endpoint": "http://h:8181/v1"}})
        r = self.run_cli("endpoint", "--model", "ornith", "--env")
        self.assertEqual(r.returncode, 0, r.stderr)
        for needle in ('export LLAMAPORT_BASE_URL="http://h:8181/v1"',
                       'export LLAMAPORT_API_KEY="sekret"',
                       'export LLAMAPORT_MODEL="ornith"',
                       '$env:LLAMAPORT_BASE_URL = "http://h:8181/v1"',
                       '$env:LLAMAPORT_MODEL = "ornith"'):
            self.assertIn(needle, r.stdout)
        self.assertNotIn("AGENT_MODEL", r.stdout)
        self.assertNotIn("LLM_BASE_URL", r.stdout)


class TestChat(CliTestCase):
    def mock_chat(self, content):
        self.handler.routes["/v1/chat/completions"] = (
            200, {"choices": [{"message": {"content": content}}]}, 0)

    def run_chat(self):
        return self.run_cli("chat", "--model", "ornith",
                            "--endpoint", f"{self.base}/v1")

    def test_no_secret_errors_without_sending(self):
        self.mock_chat("pong")
        r = self.run_chat()
        self.assertEqual(r.returncode, 1)
        self.assertIn("no secret", r.stdout)
        self.assertEqual(self.handler.posts, [])

    def test_content_parts_are_joined(self):
        self.mock_chat([{"type": "text", "text": "pon"},
                        {"type": "text", "text": "g"}])
        self.write_state({"ornith": {"secret": "s"}})
        r = self.run_chat()
        self.assertEqual(r.returncode, 0, r.stderr)
        self.assertTrue(r.stdout.rstrip().endswith("pong"))
        _, headers, _ = self.handler.posts[0]
        self.assertEqual(headers.get("Authorization"), "Bearer s")

    def test_tool_call_reply_is_reported_not_none(self):
        self.mock_chat(None)
        self.write_state({"ornith": {"secret": "s"}})
        r = self.run_chat()
        self.assertEqual(r.returncode, 1)
        self.assertIn("no text content", r.stdout)
        self.assertNotIn("Traceback", r.stderr)


if __name__ == "__main__":
    unittest.main()
