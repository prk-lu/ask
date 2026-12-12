import base64, io, json, unittest
from unittest import mock

from helpers import AskTestCase, FakeOllama, say
from ask import cli, storage


class CliTestCase(AskTestCase):
    def setUp(self):
        super().setUp()
        patcher = mock.patch.object(cli, "OLLAMA_URL", self.ollama_url)
        patcher.start()
        self.addCleanup(patcher.stop)
        settings = storage.load_settings()
        settings.update(model="fake", stats=False)
        storage.save_settings(settings)

    def chat(self, *lines, args=()):
        with mock.patch("builtins.input", side_effect=list(lines) + ["/bye"]):
            return self.quiet(cli.main, list(args))[1]


class TestChatMode(CliTestCase):
    def test_conversation_and_autosave(self):
        FakeOllama.replies = [say("Hi there"), say("You said hello")]
        out = self.chat("hello", "what did I say?")
        self.assertIn("Hi there", out)
        self.assertEqual(len(FakeOllama.requests[1]["messages"]), 4)  # system + 3 earlier turns
        self.assertEqual(storage.list_chats()[0][1]["title"], "hello")

    def test_continue_last_chat(self):
        FakeOllama.replies = [say("first answer")]
        self.chat("remember this")
        out = self.chat("and now?", args=["-c"])
        self.assertIn("resumed: remember this", out)
        self.assertIn("first answer", json.dumps(FakeOllama.requests[-1]["messages"]))

    def test_list_load_delete_chats(self):
        self.chat("one")
        self.chat("two")
        out = self.chat("/chats", "/load 2")
        self.assertIn("resumed: one", out)
        with mock.patch("ask.cli.confirm", return_value=True):
            self.chat("/chats", "/delete 1")
            self.assertEqual(len(storage.list_chats()), 1)
            self.chat("/delete all")
        self.assertEqual(storage.list_chats(), [])

    def test_help_lists_every_command(self):
        out = self.chat("/help")
        for name in ("/think", "/search", "/context", "/compact", "/remember", "/vision"):
            self.assertIn(name, out)

    def test_unknown_and_incomplete_commands(self):
        out = self.chat("/nope", "/file")
        self.assertIn("unknown command", out)
        self.assertIn("usage: /file PATH", out)


class TestSettingsCommands(CliTestCase):
    def test_settings_persist(self):
        self.chat("/system be brief", "/ctx 16384", "/stats on", "/remember I sail")
        s = storage.load_settings()
        self.assertEqual((s["system"], s["ctx"], s["stats"]), ("be brief", 16384, True))
        self.assertEqual(storage.memories(), ["I sail"])

    def test_one_run_model_is_not_saved(self):
        self.chat("/ctx 4096", args=["-m", "other"])
        s = storage.load_settings()
        self.assertEqual((s["model"], s["ctx"]), ("fake", 4096))

    def test_think_on_a_model_that_cant(self):
        self.assertIn("can't think", self.chat("/think on"))

    def test_think_on_an_on_off_model(self):
        FakeOllama.models = {"fake:latest": ["completion", "tools", "thinking"]}
        out = self.chat("/think", "/think high", "/effort off", "/think turbo")
        self.assertIn("thinking: off (default)", out)
        self.assertIn("takes /think off|on", out)
        self.assertIn("thinking: on (fake only has on or off)", out)  # high -> on
        self.assertIn("thinking: off", out)                           # /effort still works
        self.assertIn("fake takes /think off|on", out)                # turbo isn't a level
        self.assertEqual(storage.load_settings()["effort"], "off")

    def test_think_for_one_run_is_not_saved(self):
        self.chat("/ctx 4096", args=["-t", "extra"])
        self.assertEqual(storage.load_settings()["effort"], "auto")

    def test_old_think_setting_becomes_effort(self):
        storage.write_json(storage.config_file(), {"model": "fake", "think": True})
        self.assertEqual(storage.load_settings()["effort"], "medium")

    def test_search_and_its_short_name(self):
        FakeOllama.replies = [say("found it"), say("found it again")]
        from ask import tools
        with mock.patch.object(tools.REGISTRY["web_search"], "func", return_value="results") as search:
            self.chat("/search boats", "/s ships")
        self.assertEqual(search.call_count, 2)

    def test_forget_all_asks_first(self):
        storage.remember("keep me")
        with mock.patch("ask.cli.confirm", return_value=False):
            self.chat("/forget all")
        self.assertEqual(storage.memories(), ["keep me"])

    def test_context_report(self):
        out = self.chat("/context", "/compact")
        self.assertIn("of 8,192 tokens used", out)
        self.assertIn("nothing to compact yet", out)


class TestOneShot(CliTestCase):
    def test_question_with_file(self):
        FakeOllama.replies = [say("Your disk is full.")]
        path = self.write("log.txt", "ERROR: disk full")
        with mock.patch("sys.stdin", io.StringIO("")):
            out = self.quiet(cli.main, ["-f", path, "what's wrong?"])[1]
        self.assertIn("Your disk is full.", out)
        self.assertIn("ERROR: disk full", FakeOllama.requests[0]["messages"][-1]["content"])
        self.assertEqual(storage.list_chats(), [])  # one-shot questions aren't saved

    def test_piped_input(self):
        with mock.patch("sys.stdin", io.StringIO("line 1\nline 2")):
            self.quiet(cli.main, ["summarize"])
        self.assertIn("line 2", FakeOllama.requests[0]["messages"][-1]["content"])

    def test_missing_file(self):
        with self.assertRaises(SystemExit):
            self.quiet(cli.main, ["-f", "/no/such/file", "hi"])


class TestHelpers(unittest.TestCase):
    def test_copy_uses_osc52(self):
        out = io.StringIO()
        with mock.patch("sys.stdout", out):
            cli.copy_to_clipboard("hello")
        self.assertEqual(out.getvalue(), "\033]52;c;" + base64.b64encode(b"hello").decode() + "\a")

    def test_colours_only_in_a_terminal(self):
        with mock.patch.object(cli, "COLOR", False):
            self.assertEqual(cli.paint("hi", "red"), "hi")
            self.assertEqual(cli.prompt_text(), ">>> ")
        with mock.patch.object(cli, "COLOR", True):
            self.assertEqual(cli.paint("hi", "bold", "cyan"), "\033[1;36mhi\033[0m")
            self.assertIn("\001", cli.prompt_text())  # readline needs these around colour codes

    def test_stats_format(self):
        self.assertEqual(cli.format_stats({}), "")
        line = cli.format_stats({"eval_count": 50, "eval_duration": 2e9, "load_duration": 3e9})
        self.assertIn("25.0 tok/s", line)
        self.assertIn("model load 3.0s", line)


if __name__ == "__main__":
    unittest.main()


class TestClearScreen(CliTestCase):
    def test_clear_keeps_the_chat(self):
        FakeOllama.replies = [say("first"), say("second")]
        self.chat("hello", "/clear", "again")
        self.assertEqual(len(FakeOllama.requests[1]["messages"]), 4)  # the chat carried on


class TestFormat(CliTestCase):
    def test_switching_formats_and_warnings(self):
        storage.remember("keep answers simple, no markdown")
        out = self.chat("/format", "/format rich", "/format plain")
        self.assertIn("format is rich", out)
        self.assertIn("memory 1 may ask for plain replies", out)
        self.assertIn("plain text from now on", out)
        self.assertEqual(storage.load_settings()["format"], "plain")

    def test_system_prompt_follows_the_format(self):
        session = self.make_session(format="rich")
        self.assertIn("renders markdown and LaTeX", session.messages[0]["content"])
        self.assertTrue(session.messages[0]["content"].endswith("length and tone."))  # after memories
        session.settings["format"] = "plain"
        session.refresh_system()
        self.assertIn("Never use markdown", session.messages[0]["content"])


class TestCommandNotes(CliTestCase):
    def test_memory_and_format_changes_reach_the_model(self):
        FakeOllama.replies = [say("hi"), say("ok")]
        self.chat("hello", "/remember I study chemistry", "/format plain", "next")
        last = FakeOllama.requests[-1]["messages"][-1]["content"]
        self.assertIn("the user saved a memory: I study chemistry", last)
        self.assertIn("switched to plain text", last)
        self.assertIn("I study chemistry", FakeOllama.requests[-1]["messages"][0]["content"])
