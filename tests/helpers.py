"""Shared test setup: a fake Ollama server and a TestCase with throwaway folders.

No real Ollama, internet or GPU is needed to run the tests.
"""
import io, json, os, sys, tempfile, threading, unittest
from contextlib import redirect_stdout
from http.server import BaseHTTPRequestHandler, ThreadingHTTPServer
from unittest import mock

sys.path.insert(0, os.path.join(os.path.dirname(__file__), ".."))
from ask import context, storage  # noqa: E402
from ask.backend import Ollama  # noqa: E402
from ask.session import UI, Session  # noqa: E402


class FakeOllama(BaseHTTPRequestHandler):
    """Answers like Ollama. Each normal /api/chat call takes the next reply from `replies`;
    summary requests (used for context compaction) get `summary` instead."""
    protocol_version = "HTTP/1.1"
    models = {"fake:latest": ["completion", "tools"]}
    replies = []    # list of lists of chunks, one list per /api/chat call
    requests = []   # bodies sent to /api/chat (not counting summaries)
    summaries = []  # bodies of summary requests
    unloaded = []   # models asked to leave the GPU
    summary = "They talked about boats."

    @classmethod
    def reset(cls):
        cls.models = {"fake:latest": ["completion", "tools"]}
        cls.replies, cls.requests, cls.summaries, cls.unloaded = [], [], [], []
        cls.summary = "They talked about boats."

    def _send(self, body):
        self.send_response(200)
        self.send_header("Content-Length", str(len(body)))
        self.end_headers()
        self.wfile.write(body)

    def do_GET(self):
        if self.path == "/api/tags":
            self._send(json.dumps({"models": [{"name": n, "size": 8e9} for n in self.models]}).encode())
        elif self.path == "/api/ps":
            self._send(json.dumps({"models": [{"name": "fake:latest", "size": 1e10, "size_vram": 1e10}]}).encode())

    def do_POST(self):
        body = json.loads(self.rfile.read(int(self.headers["Content-Length"])))
        if self.path == "/api/show":
            name = body["model"] if body["model"] in self.models else body["model"] + ":latest"
            return self._send(json.dumps({"capabilities": self.models.get(name, [])}).encode())
        if self.path == "/api/generate":  # keep_alive 0 = unload
            FakeOllama.unloaded.append(body["model"])
            return self._send(b"{}")
        if body["messages"][0]["content"] == context.SUMMARY_PROMPT:
            FakeOllama.summaries.append(body)
            chunks = [{"message": {"content": FakeOllama.summary}}]
        else:
            FakeOllama.requests.append(body)
            chunks = FakeOllama.replies.pop(0) if FakeOllama.replies else say("ok")
        if not chunks[-1].get("done"):
            chunks = chunks + [{"done": True}]
        self._send(b"".join(json.dumps(c).encode() + b"\n" for c in chunks))

    def log_message(self, *args):
        pass


def say(text):
    return [{"message": {"content": text}}]


def call_tool(name, **arguments):
    return [{"message": {"content": "", "tool_calls": [{"function": {"name": name, "arguments": arguments}}]}}]


class RecordingUI(UI):
    """Remembers everything the session reported."""

    def __init__(self):
        self.tokens, self.thoughts, self.tools, self.notices, self.stopped, self.ends = [], [], [], [], 0, []

    def on_token(self, text): self.tokens.append(text)
    def on_thinking(self, text): self.thoughts.append(text)
    def on_tool(self, label, value): self.tools.append((label, value))
    def on_reply_end(self, stats): self.ends.append(stats)
    def on_notice(self, text): self.notices.append(text)
    def on_stopped(self): self.stopped += 1


class AskTestCase(unittest.TestCase):
    """Every test gets empty settings/chats/memory folders and a fresh fake Ollama."""

    @classmethod
    def setUpClass(cls):
        cls.server = ThreadingHTTPServer(("127.0.0.1", 0), FakeOllama)
        threading.Thread(target=cls.server.serve_forever, daemon=True).start()
        cls.ollama_url = f"http://127.0.0.1:{cls.server.server_port}"

    @classmethod
    def tearDownClass(cls):
        cls.server.shutdown()
        cls.server.server_close()

    def setUp(self):
        self.tmp = tempfile.TemporaryDirectory()
        self.addCleanup(self.tmp.cleanup)
        patcher = mock.patch.dict(os.environ, {
            "XDG_CONFIG_HOME": os.path.join(self.tmp.name, "config"),
            "XDG_DATA_HOME": os.path.join(self.tmp.name, "data")})
        patcher.start()
        self.addCleanup(patcher.stop)
        os.environ.pop("ASK_MODEL", None)
        FakeOllama.reset()

    def make_session(self, autosave=False, **settings):
        s = storage.load_settings()
        s.update(model="fake", stats=False)
        s.update(settings)
        self.ui = RecordingUI()
        return Session(Ollama(self.ollama_url), s, self.ui, autosave=autosave)

    def write(self, name, data):
        path = os.path.join(self.tmp.name, name)
        with open(path, "wb" if isinstance(data, bytes) else "w") as f:
            f.write(data)
        return path

    def quiet(self, func, *args, **kwargs):
        out = io.StringIO()
        with redirect_stdout(out):
            result = func(*args, **kwargs)
        return result, out.getvalue()
