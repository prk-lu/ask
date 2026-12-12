import base64, unittest
from unittest import mock

from helpers import AskTestCase, FakeOllama, RecordingUI, call_tool, say
from ask import context, storage


def fake_search(results):
    fake = mock.Mock()
    fake.return_value.text.return_value = results
    return mock.patch("ask.tools.DDGS", fake)


class TestAgentLoop(AskTestCase):
    def test_plain_answer(self):
        FakeOllama.replies = [say("Hello there")]
        s = self.make_session()
        s.ask("hi")
        self.assertEqual("".join(self.ui.tokens), "Hello there")
        self.assertEqual(s.last_answer, "Hello there")
        self.assertEqual(len(self.ui.ends), 1)

    def test_model_uses_calculator(self):
        FakeOllama.replies = [call_tool("calculate", expression="23*47"), say("It is 1081.")]
        s = self.make_session()
        s.ask("what is 23 times 47?")
        self.assertEqual(self.ui.tools, [("calculating", "23*47")])
        tool_msg = FakeOllama.requests[1]["messages"][-1]
        self.assertEqual((tool_msg["role"], tool_msg["content"]), ("tool", "23*47 = 1081"))

    def test_search_then_read_page(self):
        FakeOllama.replies = [call_tool("web_search", query="rudder design"),
                              call_tool("web_fetch", url="https://example.com/rudder"),
                              say("Balanced rudders need less torque.")]
        with fake_search([{"title": "Rudders", "href": "https://example.com/rudder", "body": "snippet"}]), \
                mock.patch("ask.tools.download", return_value=(
                    "https://example.com/rudder", "text/html",
                    b"<html><title>Rudders</title><p>" + b"full article text. " * 20 + b"</p></html>", "utf-8")):
            self.make_session().ask("how do rudders work?")
        self.assertEqual([t[0] for t in self.ui.tools], ["searching", "reading"])
        self.assertIn("full article text", FakeOllama.requests[2]["messages"][-1]["content"])

    def test_forced_search(self):
        with fake_search([{"title": "t", "href": "u", "body": "fresh news"}]):
            self.make_session().ask("news", force_search=True)
        roles = [m["role"] for m in FakeOllama.requests[0]["messages"]]
        self.assertEqual(roles, ["system", "user", "assistant", "tool"])

    def test_model_without_tools(self):
        FakeOllama.models = {"fake:latest": ["completion"]}
        with fake_search([{"title": "t", "href": "u", "body": "fresh news"}]):
            self.make_session().ask("news", force_search=True)
        body = FakeOllama.requests[0]
        self.assertNotIn("tools", body)
        self.assertIn("fresh news", body["messages"][-1]["content"])
        self.assertNotIn("web_fetch", body["messages"][0]["content"])  # prompt doesn't mention tools

    def test_tool_loop_has_a_limit(self):
        FakeOllama.replies = [call_tool("calculate", expression="1+1")] * 20
        self.make_session().ask("loop forever")
        self.assertEqual(len(FakeOllama.requests), 6)

    def test_huge_tool_results_are_cut(self):
        FakeOllama.replies = [call_tool("web_fetch", url="https://example.com"), say("done")]
        with mock.patch.dict("ask.tools.REGISTRY"), \
                mock.patch.object(__import__("ask.tools").tools.REGISTRY["web_fetch"], "func",
                                  return_value="x" * 1_000_000):
            self.make_session(ctx=4096).ask("read it")
        sent = FakeOllama.requests[1]["messages"][-1]["content"]
        self.assertLess(len(sent), 10_000)
        self.assertIn("cut to fit", sent)


class TestThinking(AskTestCase):
    def test_thinking_is_shown_but_not_kept(self):
        FakeOllama.models = {"fake:latest": ["completion", "tools", "thinking"]}
        FakeOllama.replies = [[{"message": {"thinking": "let me see"}}, {"message": {"content": "42"}}]]
        s = self.make_session(effort="high")
        s.ask("meaning of life?")
        self.assertIs(FakeOllama.requests[0]["think"], True)
        self.assertEqual(self.ui.thoughts, ["let me see"])
        self.assertEqual(s.messages[-1], {"role": "assistant", "content": "42"})

    def test_think_not_sent_to_models_without_it(self):
        self.make_session(effort="high").ask("hi")
        self.assertNotIn("think", FakeOllama.requests[0])


class TestStopping(AskTestCase):
    def test_stop_keeps_partial_answer(self):
        class StopAfterTwo(RecordingUI):
            def on_token(self, text):
                super().on_token(text)
                if len(self.tokens) == 2:
                    raise KeyboardInterrupt  # what Esc does
        FakeOllama.replies = [[{"message": {"content": w}} for w in ("one ", "two ", "three ")]]
        s = self.make_session()
        s.ui = StopAfterTwo()
        s.ask("count")
        self.assertEqual(s.ui.stopped, 1)
        self.assertEqual(s.messages[-1], {"role": "assistant", "content": "one two "})

    def test_stop_during_a_tool_closes_it(self):
        FakeOllama.replies = [call_tool("calculate", expression="1+1")]
        s = self.make_session()
        with mock.patch.object(__import__("ask.tools").tools.REGISTRY["calculate"], "func",
                               side_effect=KeyboardInterrupt):
            s.ask("add")
        self.assertEqual(s.messages[-1]["content"], "Cancelled by the user.")
        FakeOllama.replies = [say("ok")]
        s.ask("never mind")  # the conversation still works afterwards
        self.assertEqual(s.last_answer, "ok")


class TestAttachments(AskTestCase):
    def test_file_goes_into_the_next_message_once(self):
        s = self.make_session()
        s.attach_file(self.write("notes.txt", "the rudder uses a PID loop"))
        s.ask("how is the rudder controlled?")
        content = FakeOllama.requests[0]["messages"][-1]["content"]
        self.assertIn("PID loop", content)
        self.assertTrue(content.endswith("how is the rudder controlled?"))
        s.ask("and the sail?")
        self.assertNotIn("PID loop", FakeOllama.requests[1]["messages"][-1]["content"])

    def test_long_files_are_cut(self):
        s = self.make_session(ctx=1000)
        name, note = s.attach_file(self.write("big.txt", "x" * 50_000))
        self.assertIn("cut to", note)

    def test_binary_and_wrong_types_refused(self):
        s = self.make_session()
        with self.assertRaises(RuntimeError):
            s.attach_file(self.write("blob.bin", b"\0\1\2"))
        with self.assertRaises(RuntimeError):
            s.attach_image(self.write("notes.txt", "hi"))

    def test_image_with_vision_model(self):
        FakeOllama.models = {"fake:latest": ["completion", "tools", "vision"]}
        s = self.make_session()
        s.attach_image(self.write("pic.png", b"\x89PNG fake"))
        s.ask("what is this?")
        sent = FakeOllama.requests[0]
        self.assertEqual(sent["model"], "fake")
        self.assertEqual(base64.b64decode(sent["messages"][-1]["images"][0]), b"\x89PNG fake")

    def test_image_uses_another_model_when_needed(self):
        FakeOllama.models = {"fake:latest": ["completion", "tools"],
                             "gemma4:12b": ["completion", "tools", "vision"]}
        FakeOllama.replies = [say("a sailboat"), say("sure")]
        s = self.make_session()
        s.attach_image(self.write("pic.png", b"\x89PNG fake"))
        s.ask("what is this?")
        self.assertEqual(FakeOllama.requests[0]["model"], "gemma4:12b")
        self.assertEqual(storage.load_settings()["vision_model"], "gemma4:12b")  # remembered
        s.ask("thanks")  # back to the main model, without the image data
        self.assertEqual(FakeOllama.requests[1]["model"], "fake")
        self.assertNotIn("images", FakeOllama.requests[1]["messages"][1])

    def test_image_dropped_when_nothing_can_read_it(self):
        s = self.make_session()
        s.attach_image(self.write("pic.png", b"\x89PNG fake"))
        s.ask("what is this?")
        self.assertNotIn("images", FakeOllama.requests[0]["messages"][-1])
        self.assertTrue(any("can read images" in n for n in self.ui.notices))


class TestContext(AskTestCase):
    def fill(self, s, turns, size=2000):
        for i in range(turns):
            s.messages += [{"role": "user", "content": f"question {i} " + "q" * size},
                           {"role": "assistant", "content": f"answer {i} " + "a" * size}]

    def test_estimate(self):
        self.assertEqual(context.estimate([{"role": "user", "content": "x" * 400}]), 104)
        self.assertEqual(context.estimate([{"role": "user", "content": "", "images": ["a"]}]), 304)

    def test_split_keeps_tool_calls_with_results(self):
        msgs = [{"role": "user", "content": "1"},
                {"role": "assistant", "content": "", "tool_calls": [{"function": {"name": "calculate"}}]},
                {"role": "tool", "content": "2"}, {"role": "assistant", "content": "2"},
                {"role": "user", "content": "3"}, {"role": "assistant", "content": "4"},
                {"role": "user", "content": "5"}]
        old, recent = context.split(msgs)
        self.assertEqual([m["content"] for m in old], ["1", "", "2", "2"])
        self.assertEqual(recent[0]["content"], "3")

    def test_long_chats_get_summarized(self):
        s = self.make_session(ctx=4096)
        self.fill(s, 6)
        s.ask("what were we talking about?")
        sent = FakeOllama.requests[0]["messages"]
        self.assertIn(context.SUMMARY_TAG, sent[1]["content"])
        self.assertIn("They talked about boats.", sent[1]["content"])
        self.assertEqual(sent[-1]["content"], "what were we talking about?")
        self.assertLessEqual(context.estimate(sent), context.budget(4096))
        self.assertEqual(len(FakeOllama.summaries), 1)
        self.assertIn("question 0", FakeOllama.summaries[0]["messages"][1]["content"])
        self.assertTrue(any("summarized" in n for n in self.ui.notices))

    def test_short_chats_are_left_alone(self):
        s = self.make_session(ctx=8192)
        self.fill(s, 2, size=100)
        s.ask("hi")
        self.assertEqual(FakeOllama.summaries, [])

    def test_drops_old_turns_if_summary_fails(self):
        FakeOllama.summary = ""
        s = self.make_session(ctx=4096)
        self.fill(s, 6)
        s.ask("still there?")
        sent = FakeOllama.requests[0]["messages"]
        self.assertNotIn("question 0", str(sent))
        self.assertLessEqual(context.estimate(sent), context.budget(4096))
        self.assertTrue(any("dropped" in n for n in self.ui.notices))

    def test_one_giant_message_is_cut(self):
        s = self.make_session(ctx=2048)
        s.ask("x" * 50_000)
        sent = FakeOllama.requests[0]["messages"]
        self.assertLessEqual(context.estimate(sent), context.budget(2048))
        self.assertIn("cut to fit", sent[-1]["content"])

    def test_manual_compact(self):
        s = self.make_session()
        self.assertFalse(s.compact())  # nothing old enough yet
        self.fill(s, 4, size=50)
        self.assertTrue(s.compact())
        self.assertEqual(len(s.messages), 1 + 2 + 4)  # system, summary pair, last 2 exchanges


class TestSavedChats(AskTestCase):
    def test_autosave_and_load(self):
        FakeOllama.replies = [say("network address translation")]
        s = self.make_session(autosave=True)
        s.ask("what is NAT?")
        (cid, data), = storage.list_chats()
        self.assertEqual(data["title"], "what is NAT?")
        other = self.make_session()
        other.load(cid)
        self.assertEqual(other.last_answer, "network address translation")
        self.assertEqual(other.messages[0]["role"], "system")

    def test_memories_and_instructions_reach_the_model(self):
        storage.remember("my boat is called Ada")
        self.make_session(system="answer like a pirate").ask("hi")
        prompt = FakeOllama.requests[0]["messages"][0]["content"]
        self.assertIn("my boat is called Ada", prompt)
        self.assertIn("answer like a pirate", prompt)


if __name__ == "__main__":
    unittest.main()


class TestEffortForOllama(AskTestCase):
    def test_levels(self):
        from ask.session import ollama_think
        self.assertIs(ollama_think("auto", "qwen3.8:27b"), False)
        self.assertIs(ollama_think("low", "qwen3.8:27b"), True)
        self.assertEqual(ollama_think("low", "gpt-oss:20b"), "low")
        self.assertEqual(ollama_think("extra", "gpt-oss:20b"), "high")


class TestRepairingOldChats(AskTestCase):
    def test_garbled_characters_are_fixed_on_load(self):
        garbled = "2.3 °C, feels like −0.2 °C".encode("utf-8").decode("latin-1")
        storage.save_chat("old", "weather", "x@strata", [{"role": "user", "content": "weather?"},
                                                         {"role": "assistant", "content": garbled}])
        s = self.make_session()
        s.load("old")
        self.assertEqual(s.messages[-1]["content"], "2.3 °C, feels like −0.2 °C")
        self.assertEqual(s.last_answer, "2.3 °C, feels like −0.2 °C")

    def test_normal_text_is_left_alone(self):
        from ask.session import repair_text
        for text in ("café and naïve", "σ = 5 MPa", "Â alone", "plain"):
            self.assertEqual(repair_text(text), text)


class TestInstructionsStayCurrent(AskTestCase):
    def test_changes_apply_to_the_next_message(self):
        s = self.make_session(format="plain")
        s.settings["format"] = "rich"     # e.g. changed in another window, or a newer ask
        storage.remember("I study chemistry")
        s.ask("hi")
        system = FakeOllama.requests[0]["messages"][0]["content"]
        self.assertIn("renders markdown and LaTeX", system)
        self.assertNotIn("Never use markdown", system)
        self.assertIn("I study chemistry", system)
