import os, unittest
from unittest import mock

from helpers import AskTestCase
from ask import storage


class TestSettings(AskTestCase):
    def test_defaults_then_saved_values(self):
        self.assertEqual(storage.load_settings()["model"], "gemma-plain")
        s = storage.load_settings()
        s.update(ctx=16384, system="be brief")
        storage.save_settings(s)
        self.assertEqual(storage.load_settings()["ctx"], 16384)
        self.assertEqual(storage.load_settings()["system"], "be brief")

    def test_env_var_picks_model(self):
        with mock.patch.dict(os.environ, {"ASK_MODEL": "qwen"}):
            self.assertEqual(storage.load_settings()["model"], "qwen")


class TestMemories(AskTestCase):
    def test_remember_and_forget(self):
        storage.remember("I use ROS 2 Humble")
        storage.remember("I study mechanical engineering")
        self.assertEqual(storage.forget("1"), ["I use ROS 2 Humble"])
        self.assertEqual(storage.memories(), ["I study mechanical engineering"])
        with self.assertRaises(IndexError):
            storage.forget("5")
        storage.forget("all")
        self.assertEqual(storage.memories(), [])


class TestChats(AskTestCase):
    def test_save_list_load_delete(self):
        first = storage.new_chat_id()
        storage.save_chat(first, "what is NAT?", "fake", [{"role": "user", "content": "what is NAT?"}])
        second = storage.new_chat_id()
        self.assertNotEqual(first, second)  # same second, still unique
        later = storage.datetime.datetime(2099, 1, 1)
        with mock.patch("ask.storage.datetime.datetime") as fake_datetime:
            fake_datetime.now.return_value = later
            storage.save_chat(second, "weather?", "fake", [{"role": "user", "content": "weather?"}])
        self.assertEqual([cid for cid, _ in storage.list_chats()], [second, first])
        self.assertEqual(storage.load_chat(first)["title"], "what is NAT?")
        storage.delete_chat(first)
        self.assertEqual([cid for cid, _ in storage.list_chats()], [second])

    def test_same_time_still_newest_first(self):
        stamp = storage.datetime.datetime(2026, 1, 1)
        with mock.patch("ask.storage.datetime.datetime") as fake_datetime:
            fake_datetime.now.return_value = stamp
            first = storage.new_chat_id()
            storage.save_chat(first, "one", "fake", [])
            second = storage.new_chat_id()
            storage.save_chat(second, "two", "fake", [])
        self.assertEqual([cid for cid, _ in storage.list_chats()], [second, first])

    def test_images_are_not_stored(self):
        cid = storage.new_chat_id()
        storage.save_chat(cid, "pic", "fake", [{"role": "user", "content": "what is this", "images": ["AAAA"]}])
        stored = storage.load_chat(cid)["messages"][0]
        self.assertNotIn("images", stored)
        self.assertEqual(stored["content"], "[image attached] what is this")

    def test_missing_chat(self):
        with self.assertRaises(FileNotFoundError):
            storage.load_chat("nope")


if __name__ == "__main__":
    unittest.main()
