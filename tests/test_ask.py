"""Tests for ask. Run with:  python -m unittest discover -s tests -v

No real Ollama, internet or GPU needed: a fake Ollama server runs inside the test,
and web search and weather are replaced with canned answers.
"""
import base64, io, json, os, shutil, sys, tempfile, threading, unittest
from contextlib import redirect_stdout
from http.server import BaseHTTPRequestHandler, ThreadingHTTPServer
from unittest import mock

sys.path.insert(0, os.path.join(os.path.dirname(__file__), ".."))
import ask  # noqa: E402


# ---------- a fake Ollama server ----------

class FakeOllama(BaseHTTPRequestHandler):
    """Answers like Ollama. Each /api/chat call takes the next reply from `replies`."""
    protocol_version = "HTTP/1.1"
    caps = ["completion", "tools"]
    replies = []   # list of lists of chunks, one list per /api/chat call
    requests = []  # bodies the client sent to /api/chat

    def _json(self, obj):
        body = json.dumps(obj).encode()
        self.send_response(200)
        self.send_header("Content-Length", str(len(body)))
        self.end_headers()
        self.wfile.write(body)

    def do_GET(self):
        if self.path == "/api/tags":
            self._json({"models": [{"name": "fake:latest", "size": 8e9}]})
        elif self.path == "/api/ps":
            self._json({"models": [{"name": "fake:latest", "size": 1e10, "size_vram": 1e10}]})

    def do_POST(self):
        body = json.loads(self.rfile.read(int(self.headers["Content-Length"])))
        if self.path == "/api/show":
            return self._json({"capabilities": FakeOllama.caps})
        FakeOllama.requests.append(body)
        chunks = FakeOllama.replies.pop(0) if FakeOllama.replies else [{"message": {"content": "ok"}}]
        if not chunks[-1].get("done"):
            chunks = chunks + [{"done": True}]
        lines = b"".join(json.dumps(c).encode() + b"\n" for c in chunks)
        self.send_response(200)
        self.send_header("Content-Length", str(len(lines)))
        self.end_headers()
        self.wfile.write(lines)

    def log_message(self, *args):
        pass


def say(text):
    return [{"message": {"content": text}}]


def call_tool(name, **arguments):
    return [{"message": {"content": "", "tool_calls": [{"function": {"name": name, "arguments": arguments}}]}}]


class AskTestCase(unittest.TestCase):
    """Every test gets its own empty settings/chats/memory folders and fresh state."""

    @classmethod
    def setUpClass(cls):
        cls.server = ThreadingHTTPServer(("127.0.0.1", 0), FakeOllama)
        threading.Thread(target=cls.server.serve_forever, daemon=True).start()

    @classmethod
    def tearDownClass(cls):
        cls.server.shutdown()

    def setUp(self):
        self.tmp = tempfile.TemporaryDirectory()
        env = {"XDG_CONFIG_HOME": os.path.join(self.tmp.name, "config"),
               "XDG_DATA_HOME": os.path.join(self.tmp.name, "data")}
        self.env = mock.patch.dict(os.environ, env)
        self.env.start()
        os.environ.pop("ASK_MODEL", None)
        self.url = mock.patch.object(ask, "OLLAMA", f"http://127.0.0.1:{self.server.server_port}")
        self.url.start()
        self.saved_state = dict(ask.STATE)
        ask.STATE.update(model="fake", ctx=8192, think=False, stats=False, system="",
                         caps=["completion", "tools"], chat_id=None, title="", pending=[],
                         last_answer="", listing=[])
        FakeOllama.caps, FakeOllama.replies, FakeOllama.requests = ["completion", "tools"], [], []

    def tearDown(self):
        ask.STATE.clear()
        ask.STATE.update(self.saved_state)
        self.url.stop()
        self.env.stop()
        self.tmp.cleanup()

    def run_quiet(self, func, *args, **kwargs):
        out = io.StringIO()
        with redirect_stdout(out):
            result = func(*args, **kwargs)
        return result, out.getvalue()


# ---------- calculator ----------

class TestCalculator(AskTestCase):
    def test_arithmetic(self):
        self.assertEqual(ask.calculate("23*47"), "23*47 = 1081")
        self.assertEqual(ask.calculate("(3+4)**2/7"), "(3+4)**2/7 = 7")
        self.assertEqual(ask.calculate("2^10"), "2^10 = 1024")
        self.assertEqual(ask.calculate("17 % 5"), "17 % 5 = 2")

    def test_functions_and_constants(self):
        self.assertEqual(ask.calculate("sqrt(2)*pi"), "sqrt(2)*pi = 4.44288293816")
        self.assertEqual(ask.calculate("round(e, 3)"), "round(e, 3) = 2.718")
        self.assertEqual(ask.calculate("factorial(10)"), "factorial(10) = 3628800")

    def test_refuses_code(self):
        for bad in ("__import__('os').system('ls')", "open('/etc/passwd')", "(1).__class__",
                    "[x for x in range(9)]", "lambda: 1", "'a' * 5"):
            self.assertTrue(ask.calculate(bad).startswith("Could not calculate"), bad)

    def test_refuses_huge_numbers(self):
        self.assertIn("too large", ask.calculate("9**9**9"))
        self.assertIn("too large", ask.calculate("factorial(100000)"))

    def test_math_errors_are_reported(self):
        self.assertIn("division by zero", ask.calculate("1/0"))
        self.assertIn("Could not calculate", ask.calculate("sqrt(-1)"))


# ---------- memory, custom instructions and settings ----------

class TestMemoryAndSettings(AskTestCase):
    def test_remember_and_forget(self):
        ask.remember("I use ROS 2 Humble")
        ask.remember("I study mechanical engineering")
        self.assertEqual(len(ask.memories()), 2)
        self.assertEqual(ask.forget("1"), ["I use ROS 2 Humble"])
        self.assertEqual(ask.memories(), ["I study mechanical engineering"])
        with self.assertRaises(IndexError):
            ask.forget("5")
        ask.forget("all")
        self.assertEqual(ask.memories(), [])

    def test_memories_and_instructions_reach_the_model(self):
        ask.remember("my boat is called Ada")
        ask.STATE["system"] = "answer like a pirate"
        prompt = ask.system_prompt()
        self.assertIn("my boat is called Ada", prompt)
        self.assertIn("answer like a pirate", prompt)

    def test_settings_survive_a_restart(self):
        messages = ask.new_chat()
        self.run_quiet(ask.handle_command, "/system", "be brief", messages)
        self.run_quiet(ask.handle_command, "/ctx", "16384", messages)
        self.run_quiet(ask.handle_command, "/stats", "on", messages)
        ask.STATE.update(system="", ctx=1, stats=False)
        ask.load_config()
        self.assertEqual((ask.STATE["system"], ask.STATE["ctx"], ask.STATE["stats"]),
                         ("be brief", 16384, True))

    def test_remember_updates_current_chat(self):
        messages = ask.new_chat()
        self.run_quiet(ask.handle_command, "/remember", "I like short answers", messages)
        self.assertIn("I like short answers", messages[0]["content"])

    def test_forget_all_asks_first(self):
        ask.remember("keep me")
        with mock.patch("builtins.input", return_value="n"):
            self.run_quiet(ask.handle_command, "/forget", "all", ask.new_chat())
        self.assertEqual(ask.memories(), ["keep me"])

    def test_think_refused_without_support(self):
        _, out = self.run_quiet(ask.handle_command, "/think", "on", ask.new_chat())
        self.assertIn("doesn't support thinking", out)
        self.assertFalse(ask.STATE["think"])


# ---------- saved chats ----------

class TestChats(AskTestCase):
    def make_chat(self, question, reply):
        messages = ask.new_chat()
        ask.STATE["title"] = question
        messages += [{"role": "user", "content": question}, {"role": "assistant", "content": reply}]
        ask.save_chat(messages)
        return ask.STATE["chat_id"]

    def test_save_list_load_delete(self):
        first = self.make_chat("what is NAT?", "network address translation")
        later = ask.datetime.datetime(2099, 1, 1)
        with mock.patch("ask.datetime.datetime") as fake_datetime:
            fake_datetime.now.return_value = later
            second = self.make_chat("weather in Vancouver?", "rainy")
        self.assertEqual([cid for cid, _ in ask.list_chats()], [second, first])  # newest first

        messages, data = ask.load_chat(first)
        self.assertEqual(data["title"], "what is NAT?")
        self.assertEqual(messages[0]["role"], "system")
        self.assertEqual(messages[-1]["content"], "network address translation")
        self.assertEqual(ask.STATE["last_answer"], "network address translation")

        ask.delete_chat(first)
        self.assertEqual([cid for cid, _ in ask.list_chats()], [second])

    def test_empty_chats_are_not_saved(self):
        ask.save_chat(ask.new_chat())
        self.assertEqual(ask.list_chats(), [])

    def test_images_are_not_stored(self):
        messages = ask.new_chat()
        ask.STATE["title"] = "what is this"
        messages.append({"role": "user", "content": "what is this", "images": ["AAAA"]})
        ask.save_chat(messages)
        stored = ask.list_chats()[0][1]["messages"][0]
        self.assertNotIn("images", stored)
        self.assertTrue(stored["content"].startswith("[image attached]"))

    def test_delete_by_number_and_all(self):
        self.make_chat("one", "1")
        self.make_chat("two", "2")
        messages = ask.new_chat()
        self.run_quiet(ask.handle_command, "/chats", "", messages)
        self.run_quiet(ask.handle_command, "/delete", "1", messages)
        self.assertEqual(len(ask.list_chats()), 1)
        with mock.patch("builtins.input", return_value="y"):
            self.run_quiet(ask.handle_command, "/delete", "all", messages)
        self.assertEqual(ask.list_chats(), [])


# ---------- files, images and piped text ----------

class TestAttachments(AskTestCase):
    def write(self, name, data):
        path = os.path.join(self.tmp.name, name)
        with open(path, "wb") as f:
            f.write(data)
        return path

    def test_text_file_goes_into_the_message(self):
        name, note = ask.attach_file(self.write("notes.txt", b"the rudder uses a PID loop"))
        msg = ask.build_user_message("how is the rudder controlled?")
        self.assertIn("notes.txt", msg["content"])
        self.assertIn("PID loop", msg["content"])
        self.assertTrue(msg["content"].endswith("how is the rudder controlled?"))
        self.assertEqual(ask.STATE["pending"], [])  # attachments are used once

    def test_long_files_are_cut_to_fit(self):
        ask.STATE["ctx"] = 1000
        name, text, note = ask.read_file(self.write("big.txt", b"x" * 50_000))
        self.assertLess(len(text), 50_000)
        self.assertIn("cut to", note)

    @unittest.skipUnless(shutil.which("pdftotext"), "needs poppler-utils")
    def test_pdf(self):
        pdf = os.path.join(os.path.dirname(__file__), "sample.pdf")
        name, text, note = ask.read_file(pdf)
        self.assertEqual(name, "sample.pdf")
        self.assertIn("Rudder gain is 0.8", text)

    def test_binary_files_are_refused(self):
        with self.assertRaises(RuntimeError):
            ask.read_file(self.write("blob.bin", b"\0\1\2\3"))

    def test_images_are_sent_as_base64(self):
        ask.STATE["caps"] = ["completion", "vision"]
        ask.attach_image(self.write("pic.png", b"\x89PNG fake"))
        msg = ask.build_user_message("what is this?")
        self.assertEqual(base64.b64decode(msg["images"][0]), b"\x89PNG fake")

    def test_wrong_image_type_is_refused(self):
        with self.assertRaises(RuntimeError):
            ask.attach_image(self.write("notes.txt", b"hi"))


# ---------- the agent loop, against the fake Ollama ----------

class TestAgentLoop(AskTestCase):
    def test_model_uses_calculator(self):
        FakeOllama.replies = [call_tool("calculate", expression="23*47"), say("It is 1081.")]
        messages = ask.new_chat()
        _, out = self.run_quiet(ask.answer, messages, "what is 23 times 47?")
        self.assertIn("[calculating: 23*47]", out)
        self.assertIn("It is 1081.", out)
        tool_msg = FakeOllama.requests[1]["messages"][-1]
        self.assertEqual(tool_msg["role"], "tool")
        self.assertEqual(tool_msg["content"], "23*47 = 1081")
        self.assertEqual(ask.STATE["last_answer"], "It is 1081.")

    def test_model_uses_web_search(self):
        fake = mock.Mock()
        fake.return_value.text.return_value = [{"title": "Ubuntu", "href": "https://ubuntu.com",
                                                "body": "26.10 is out"}]
        FakeOllama.replies = [call_tool("web_search", query="latest ubuntu"), say("26.10")]
        with mock.patch("ask.DDGS", fake):
            _, out = self.run_quiet(ask.answer, ask.new_chat(), "latest ubuntu?")
        self.assertIn("[searching: latest ubuntu]", out)
        self.assertIn("26.10 is out", FakeOllama.requests[1]["messages"][-1]["content"])

    def test_forced_search(self):
        fake = mock.Mock()
        fake.return_value.text.return_value = [{"title": "t", "href": "u", "body": "fresh news"}]
        with mock.patch("ask.DDGS", fake):
            self.run_quiet(ask.answer, ask.new_chat(), "news", force_search=True)
        roles = [m["role"] for m in FakeOllama.requests[0]["messages"]]
        self.assertEqual(roles, ["system", "user", "assistant", "tool"])

    def test_model_without_tools(self):
        ask.STATE["caps"] = ["completion"]
        fake = mock.Mock()
        fake.return_value.text.return_value = [{"title": "t", "href": "u", "body": "fresh news"}]
        with mock.patch("ask.DDGS", fake):
            self.run_quiet(ask.answer, ask.new_chat(), "news", force_search=True)
        body = FakeOllama.requests[0]
        self.assertNotIn("tools", body)
        self.assertIn("fresh news", body["messages"][-1]["content"])

    def test_thinking_is_shown_but_not_kept(self):
        ask.STATE.update(caps=["completion", "thinking"], think=True)
        FakeOllama.replies = [[{"message": {"thinking": "let me see"}}, {"message": {"content": "42"}}]]
        messages = ask.new_chat()
        _, out = self.run_quiet(ask.answer, messages, "meaning of life?")
        self.assertTrue(FakeOllama.requests[0]["think"])
        self.assertIn("let me see", out)
        self.assertEqual(messages[-1], {"role": "assistant", "content": "42"})

    def test_think_not_sent_to_models_without_it(self):
        ask.STATE["think"] = True
        self.run_quiet(ask.answer, ask.new_chat(), "hi")
        self.assertNotIn("think", FakeOllama.requests[0])

    def test_speed_stats(self):
        ask.STATE["stats"] = True
        FakeOllama.replies = [[{"message": {"content": "hi"}},
                               {"done": True, "eval_count": 50, "eval_duration": 2_000_000_000}]]
        _, out = self.run_quiet(ask.answer, ask.new_chat(), "hello")
        self.assertIn("50 tokens", out)
        self.assertIn("25.0 tok/s", out)

    def test_tool_loop_has_a_limit(self):
        FakeOllama.replies = [call_tool("calculate", expression="1+1")] * 20
        self.run_quiet(ask.answer, ask.new_chat(), "loop forever")
        self.assertEqual(len(FakeOllama.requests), ask.MAX_TOOL_ROUNDS + 1)

    def test_chat_mode_end_to_end(self):
        FakeOllama.replies = [say("Hi Luke"), say("You said hello")]
        with mock.patch("builtins.input", side_effect=["hello", "what did I say?", "/bye"]):
            _, out = self.run_quiet(ask.main, [])
        self.assertIn("Hi Luke", out)
        self.assertEqual(len(FakeOllama.requests[1]["messages"]), 4)  # system + 3 earlier turns
        self.assertEqual(ask.list_chats()[0][1]["title"], "hello")

    def test_continue_last_chat(self):
        FakeOllama.replies = [say("first answer")]
        with mock.patch("builtins.input", side_effect=["remember this", "/bye"]):
            self.run_quiet(ask.main, [])
        with mock.patch("builtins.input", side_effect=["and now?", "/bye"]):
            _, out = self.run_quiet(ask.main, ["-c"])
        self.assertIn("resumed: remember this", out)
        self.assertIn("first answer", json.dumps(FakeOllama.requests[-1]["messages"]))

    def test_one_shot_with_file(self):
        path = os.path.join(self.tmp.name, "log.txt")
        with open(path, "w") as f:
            f.write("ERROR: disk full")
        FakeOllama.replies = [say("Your disk is full.")]
        with mock.patch("sys.stdin", io.StringIO("")):
            _, out = self.run_quiet(ask.main, ["-f", path, "what's wrong?"])
        self.assertIn("Your disk is full.", out)
        self.assertIn("ERROR: disk full", FakeOllama.requests[0]["messages"][-1]["content"])

    def test_piped_input(self):
        FakeOllama.replies = [say("ok")]
        with mock.patch("sys.stdin", io.StringIO("line 1\nline 2")):
            self.run_quiet(ask.main, ["summarize"])
        self.assertIn("line 2", FakeOllama.requests[0]["messages"][-1]["content"])


# ---------- small helpers ----------

class TestHelpers(AskTestCase):
    def test_copy_uses_osc52(self):
        _, out = self.run_quiet(ask.copy_to_clipboard, "hello")
        self.assertEqual(out, "\033]52;c;" + base64.b64encode(b"hello").decode() + "\a")

    def test_weather_formatting(self):
        geo = {"results": [{"name": "Vancouver", "admin1": "BC", "country": "Canada",
                            "latitude": 49.2, "longitude": -123.1}]}
        forecast = {"current": {"time": "now", "temperature_2m": 6, "apparent_temperature": 3,
                                "weather_code": 61, "wind_speed_10m": 14, "precipitation": 0.4},
                    "daily": {"time": ["d1"], "temperature_2m_min": [2], "temperature_2m_max": [7],
                              "precipitation_probability_max": [90], "weather_code": [63]}}
        replies = iter([geo, forecast])
        fake_get = mock.Mock(side_effect=lambda *a, **k: mock.Mock(json=lambda: next(replies)))
        with mock.patch("ask.requests.get", fake_get):
            text = ask.get_weather("Vancouver")
        self.assertIn("Vancouver, BC, Canada", text)
        self.assertIn("6C, feels like 3C, light rain", text)
        self.assertIn("d1: 2 to 7C, rain, 90% chance", text)

    def test_unknown_tool(self):
        self.assertIn("Unknown tool", ask.run_tool({"function": {"name": "rm_rf"}}))

    def test_stats_format(self):
        self.assertEqual(ask.format_stats({}), "")
        self.assertIn("model load 3.0s", ask.format_stats(
            {"eval_count": 10, "eval_duration": 1e9, "load_duration": 3e9}))


if __name__ == "__main__":
    unittest.main()
