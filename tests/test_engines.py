"""OpenAI-style servers (like Strata) and switching between them and Ollama."""
import json, shlex, sys, threading
from http.server import BaseHTTPRequestHandler, ThreadingHTTPServer
from unittest import mock

from helpers import AskTestCase, FakeOllama, RecordingUI, say
from ask import backend, storage
from ask.backend import BackendError, Engine, OpenAICompat, Router, to_openai
from ask.session import Session


class FakeOpenAI(BaseHTTPRequestHandler):
    """Answers like an OpenAI-style server. /_up and /_down switch it on and off,
    standing in for an engine's start and stop commands."""
    protocol_version = "HTTP/1.0"  # one request per connection, so none are left open at the end
    up = True
    vision = False
    refuse_effort = False  # act like a server that rejects reasoning_effort
    replies, requests = [], []

    @classmethod
    def reset(cls):
        cls.up, cls.vision, cls.refuse_effort, cls.replies, cls.requests = True, False, False, [], []

    def _send(self, status, body, kind="application/json"):
        self.send_response(status)
        self.send_header("Content-Type", kind)
        self.send_header("Content-Length", str(len(body)))
        self.end_headers()
        self.wfile.write(body)

    def do_GET(self):
        if self.path in ("/_up", "/_down"):
            FakeOpenAI.up = self.path == "/_up"
            return self._send(200, b"ok")
        if not FakeOpenAI.up:
            return self._send(503, b"down")
        inputs = ["text", "image"] if FakeOpenAI.vision else ["text"]
        model = {"id": "qwen4-test", "object": "model", "status": {"value": "loaded"},
                 "max_model_len": 32768, "architecture": {"input_modalities": inputs}}
        self._send(200, json.dumps({"object": "list", "data": [model]}).encode())

    def do_POST(self):
        body = json.loads(self.rfile.read(int(self.headers["Content-Length"])))
        if not FakeOpenAI.up:
            return self._send(503, b"down")
        if FakeOpenAI.refuse_effort and "reasoning_effort" in body:
            return self._send(400, b'{"error": "unknown field reasoning_effort"}')
        FakeOpenAI.requests.append(body)
        chunks = FakeOpenAI.replies.pop(0) if FakeOpenAI.replies else oa_say("ok")
        # raw UTF-8 and no charset in the header, like Strata sends
        stream = b"".join(b"data: " + json.dumps(c, ensure_ascii=False).encode() + b"\n\n" for c in chunks)
        stream += b"data: [DONE]\n\n"
        self._send(200, stream, "text/event-stream")

    def log_message(self, *args):
        pass


def oa_say(text, tokens=7):
    return [{"choices": [{"delta": {"role": "assistant"}}]},
            {"choices": [{"delta": {"content": text}}]},
            {"choices": [], "usage": {"prompt_tokens": 50, "completion_tokens": tokens}}]


def oa_call(name, **arguments):
    args = json.dumps(arguments)
    half = len(args) // 2  # arguments arrive in pieces, as real servers send them
    return [{"choices": [{"delta": {"tool_calls": [{"index": 0, "id": "call_abc", "type": "function",
                                                    "function": {"name": name, "arguments": args[:half]}}]}}]},
            {"choices": [{"delta": {"tool_calls": [{"index": 0, "function": {"arguments": args[half:]}}]}}]}]


class EngineTestCase(AskTestCase):
    def setUp(self):
        super().setUp()
        FakeOpenAI.reset()
        self.server = ThreadingHTTPServer(("127.0.0.1", 0), FakeOpenAI)
        threading.Thread(target=self.server.serve_forever, daemon=True).start()
        self.addCleanup(self.server.server_close)
        self.addCleanup(self.server.shutdown)
        self.url = f"http://127.0.0.1:{self.server.server_port}"
        for name, seconds in (("START_WAIT", 10), ("STOP_WAIT", 5)):
            patcher = mock.patch.object(Engine, name, seconds)
            patcher.start()
            self.addCleanup(patcher.stop)

    def hit(self, path):
        code = f"import urllib.request; urllib.request.urlopen('{self.url}{path}').close()"
        return shlex.join([sys.executable, "-W", "ignore", "-c", code])

    def engines(self, start=True, stop=True):
        cfg = {"url": self.url}
        if start:
            cfg["start"] = self.hit("/_up")
        if stop:
            cfg["stop"] = self.hit("/_down")
        return {"strata": cfg}

    def router(self, **kw):
        return Router(self.ollama_url, self.engines(**kw))


class TestTranslation(EngineTestCase):
    def test_messages_become_openai_style(self):
        messages = [
            {"role": "system", "content": "be brief"},
            {"role": "user", "content": "look", "images": ["iVBORw0KGgo="]},
            {"role": "assistant", "content": "", "tool_calls": [
                {"function": {"name": "calculate", "arguments": {"expression": "2+2"}}},
                {"id": "x9", "function": {"name": "web_search", "arguments": {"query": "boats"}}}]},
            {"role": "tool", "tool_name": "calculate", "content": "4"},
            {"role": "tool", "tool_name": "web_search", "content": "results"},
        ]
        out = to_openai(messages)
        self.assertEqual(out[1]["content"][1]["image_url"]["url"], "data:image/png;base64,iVBORw0KGgo=")
        first, second = out[2]["tool_calls"]
        self.assertEqual(json.loads(first["function"]["arguments"]), {"expression": "2+2"})
        self.assertEqual(second["id"], "x9")
        self.assertEqual([m["tool_call_id"] for m in out[3:]], [first["id"], "x9"])

    def test_streaming_reply(self):
        FakeOpenAI.replies = [[{"choices": [{"delta": {"reasoning_content": "hmm"}}]}] + oa_say("Hi", tokens=3)]
        events = list(OpenAICompat(self.url).chat("qwen4-test", [{"role": "user", "content": "hey"}]))
        self.assertEqual([(e["type"], e.get("text")) for e in events[:2]], [("thinking", "hmm"), ("token", "Hi")])
        self.assertEqual(events[-1]["stats"]["eval_count"], 3)
        self.assertTrue(FakeOpenAI.requests[0]["stream"])

    def test_non_english_characters_survive(self):
        FakeOpenAI.replies = [oa_say("2.3 °C, feels like −0.2 °C — σ = 5 MPa")]
        events = list(OpenAICompat(self.url).chat("qwen4-test", [{"role": "user", "content": "weather"}]))
        self.assertEqual(events[0]["text"], "2.3 °C, feels like −0.2 °C — σ = 5 MPa")

    def test_effort_is_sent_and_dropped_if_refused(self):
        client = OpenAICompat(self.url, "strata")
        list(client.chat("qwen4-test", [{"role": "user", "content": "hi"}], effort="extra"))
        self.assertEqual(FakeOpenAI.requests[-1]["reasoning_effort"], "xhigh")
        list(client.chat("qwen4-test", [{"role": "user", "content": "hi"}], effort="auto"))
        self.assertNotIn("reasoning_effort", FakeOpenAI.requests[-1])
        FakeOpenAI.refuse_effort = True
        events = list(client.chat("qwen4-test", [{"role": "user", "content": "hi"}], effort="low"))
        self.assertEqual(events[0]["type"], "notice")
        self.assertEqual(events[1]["text"], "ok")  # asked again without it
        self.assertTrue(client.config["no_effort"])
        list(client.chat("qwen4-test", [{"role": "user", "content": "hi"}], effort="low"))
        self.assertNotIn("reasoning_effort", FakeOpenAI.requests[-1])  # not tried again

    def test_tool_call_arguments_in_pieces(self):
        FakeOpenAI.replies = [oa_call("calculate", expression="17*23")]
        events = list(OpenAICompat(self.url).chat("qwen4-test", [{"role": "user", "content": "math"}]))
        calls = [e for e in events if e["type"] == "tool_calls"][0]["calls"]
        self.assertEqual(calls, [{"id": "call_abc", "function": {"name": "calculate",
                                                                 "arguments": {"expression": "17*23"}}}])

    def test_server_errors(self):
        FakeOpenAI.up = False
        with self.assertRaisesRegex(BackendError, "said"):
            list(OpenAICompat(self.url, "strata").chat("qwen4-test", []))
        with self.assertRaisesRegex(BackendError, "can't reach strata"):
            list(OpenAICompat("http://127.0.0.1:1", "strata").chat("qwen4-test", []))


class TestRouter(EngineTestCase):
    def test_models_and_what_they_can_do(self):
        FakeOpenAI.vision = True
        r = self.router()
        names = [m["name"] for m in r.models()]
        self.assertEqual(names, ["fake:latest", "qwen4-test@strata"])
        self.assertTrue(r.has_model("qwen4-test@strata"))
        self.assertFalse(r.has_model("other@strata"))
        self.assertEqual(r.caps("qwen4-test@strata"), ["completion", "tools", "vision"])
        self.assertEqual(r.context_limit("qwen4-test@strata"), 32768)
        self.assertEqual(r.resolve("strata"), "qwen4-test@strata")
        self.assertEqual(r.split("hf.co/someone/model@main")[0], None)  # not an engine: Ollama's

    def test_remembers_models_while_off(self):
        r = self.router()
        r.models()
        FakeOpenAI.up = False
        listed = [m for m in r.models() if m.get("engine")]
        self.assertEqual(listed, [{"name": "qwen4-test@strata", "engine": "strata", "running": False}])
        self.assertEqual(r.context_limit("qwen4-test@strata"), 32768)

    def test_swaps_the_gpu_between_ollama_and_an_engine(self):
        FakeOpenAI.up = False
        r = self.router()
        notes = list(r.prepare("qwen4-test@strata"))
        self.assertTrue(FakeOpenAI.up)                      # started
        self.assertEqual(FakeOllama.unloaded, ["fake:latest"])  # Ollama's model made room first
        self.assertIn("starting strata (this can take a minute)", notes)
        self.assertEqual(list(r.prepare("qwen4-test@strata")), [])  # already running: nothing to do
        self.assertEqual(list(r.prepare("fake")), ["stopping strata to free the GPU"])
        self.assertFalse(FakeOpenAI.up)

    def test_engine_without_a_start_command(self):
        FakeOpenAI.up = False
        r = self.router(start=False, stop=False)
        with self.assertRaisesRegex(BackendError, "/engine add strata"):
            list(r.prepare("qwen4-test@strata"))
        FakeOpenAI.up = True
        self.assertEqual(list(r.prepare("fake")), [])  # no stop command: left alone

    def test_stop_command_that_does_nothing(self):
        r = self.router()
        r.engine_configs["strata"]["stop"] = shlex.join([sys.executable, "-c", "print('nope')"])
        with self.assertRaisesRegex(BackendError, "still running after its stop command: nope"):
            list(r.prepare("fake"))

    def test_cant_download_engine_models(self):
        with self.assertRaisesRegex(BackendError, "can't download"):
            self.router().pull("qwen4-test@strata")


class TestSessionOnAnEngine(EngineTestCase):
    def make(self, **settings):
        s = dict(storage.load_settings(), model="fake", stats=False, **settings)
        s["engines"] = self.engines()
        self.ui = RecordingUI()
        return Session(Router(self.ollama_url, s["engines"]), s, self.ui)

    def test_switch_and_use_tools(self):
        session = self.make(ctx=65536)
        session.set_model("qwen4-test@strata")
        self.assertEqual(session.ctx(), 32768)  # capped at what the server allows
        FakeOpenAI.replies = [oa_call("calculate", expression="17*23"), oa_say("391")]
        session.ask("what is 17*23?")
        self.assertEqual(self.ui.tools, [("calculating", "17*23")])
        second = FakeOpenAI.requests[1]["messages"]
        self.assertEqual(second[-1], {"role": "tool", "tool_call_id": "call_abc", "content": "17*23 = 391"})
        self.assertEqual(session.messages[-1]["content"], "391")
        self.assertEqual(FakeOllama.requests, [])  # Ollama wasn't used
        self.assertIn("You are the model qwen4-test, running locally", second[0]["content"])

    def test_back_to_ollama_stops_the_engine(self):
        session = self.make()
        session.set_model("qwen4-test@strata")
        session.set_model("fake")
        self.assertFalse(FakeOpenAI.up)
        self.assertIn("stopping strata to free the GPU", self.ui.notices)
        FakeOllama.replies = [say("hi from ollama")]
        session.ask("hello")
        self.assertEqual(session.messages[-1]["content"], "hi from ollama")

    def test_failed_start_leaves_the_model_unchanged(self):
        session = self.make()
        session.settings["engines"]["strata"]["start"] = "/no/such/command"
        FakeOpenAI.up = False
        with self.assertRaisesRegex(BackendError, "start command"):
            session.set_model("qwen4-test@strata")
        self.assertEqual(session.settings["model"], "fake")


class TestEngineCommands(EngineTestCase):
    def setUp(self):
        super().setUp()
        from ask import cli
        self.cli = cli
        patcher = mock.patch.object(cli, "OLLAMA_URL", self.ollama_url)
        patcher.start()
        self.addCleanup(patcher.stop)
        storage.save_settings(dict(storage.load_settings(), model="fake", stats=False))

    def chat(self, *lines):
        with mock.patch("builtins.input", side_effect=list(lines) + ["/bye"]):
            return self.quiet(self.cli.main, [])[1]

    def test_add_switch_and_stop(self):
        add = f"/engine add strata {self.url} --start {shlex.quote(self.hit('/_up'))} " \
              f"--stop {shlex.quote(self.hit('/_down'))}"
        out = self.chat(add, "/model", "/model strata", "/ps", "/engine stop strata", "/engine")
        self.assertIn("added strata: serving qwen4-test@strata", out)
        self.assertIn("qwen4-test@strata", out)
        self.assertIn("now using qwen4-test@strata", out)
        self.assertIn("qwen4-test@strata: running in strata, context 32768", out)
        self.assertIn("stopped strata", out)
        saved = storage.load_settings()
        self.assertEqual(saved["model"], "qwen4-test@strata")
        self.assertEqual(saved["engines"]["strata"]["url"], self.url)
        self.assertIn("qwen4-test", saved["engines"]["strata"]["models"])
        out = self.chat("hello")  # next time it starts the engine on its own
        self.assertIn("starting strata", out)
        self.assertTrue(FakeOpenAI.up)

    def test_think_levels_on_an_engine(self):
        add = f"/engine add strata {self.url} --start {shlex.quote(self.hit('/_up'))}"
        out = self.chat(add, "/model strata", "/think", "/think on", "/think extra")
        self.assertIn("takes /think off|low|medium|high|extra", out)
        self.assertIn("thinking: the model's default", out)   # on -> its default level
        self.assertIn("thinking: extra", out)
        FakeOpenAI.replies = [oa_say("deep thoughts")]
        self.chat("why?")
        self.assertEqual(FakeOpenAI.requests[-1]["reasoning_effort"], "xhigh")

    def test_bad_engine_input(self):
        out = self.chat("/engine add strata", "/engine stop nope", f"/engine add strata {self.url}",
                        "/model nope@strata", "/engine stop strata", "/engine remove strata")
        self.assertIn("usage: /engine add", out)
        self.assertIn("no engine called nope", out)
        self.assertIn("doesn't serve nope", out)
        self.assertIn("doesn't know how to stop strata", out)
        self.assertIn("removed strata", out)


class TestStartFailures(EngineTestCase):
    def test_start_command_that_fails(self):
        FakeOpenAI.up = False
        r = self.router()
        r.engine_configs["strata"]["start"] = shlex.join([sys.executable, "-c", "raise SystemExit(3)"])
        with self.assertRaisesRegex(BackendError, r"start command failed \(exit 3\)"):
            list(r.prepare("qwen4-test@strata"))
