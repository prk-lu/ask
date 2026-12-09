"""The agent itself: one conversation with a model, its tools and its context.

Session never prints. It reports what happens to a UI object (on_token, on_tool, ...),
so the same core can drive the terminal, a chat bot or a web page.
"""
import datetime
from contextlib import closing

from . import context, storage, tools
from .attachments import fit_text, read_file, read_image
from .backend import BackendError

MAX_TOOL_ROUNDS = 5         # tool calls per question, so it can't loop forever
ATTACH_SHARE = 0.6          # an attached file may use this share of the context
TOOL_RESULT_SHARE = 0.35    # one tool result may use this share of the context


class UI:
    """What a front end can react to. These defaults do nothing, so Session works headless."""

    def on_token(self, text): pass          # a piece of the answer
    def on_thinking(self, text): pass       # a piece of the model's reasoning
    def on_tool(self, label, value): pass   # a tool is about to run
    def on_reply_end(self, stats): pass     # the answer finished (stats from Ollama)
    def on_notice(self, text): pass         # something worth telling the user
    def on_stopped(self): pass              # the user cancelled the answer


class Session:
    def __init__(self, backend, settings, ui=None, autosave=False):
        self.backend = backend
        self.settings = settings
        self.ui = ui or UI()
        self.autosave = autosave
        self.caps = backend.caps(settings["model"])
        self.new()

    # ---------- conversation state ----------

    def new(self):
        self.chat_id, self.title, self.pending, self.last_answer = None, "", [], ""
        self._partial = ""
        self.messages = [{"role": "system", "content": self.system_prompt()}]

    def can(self, feature, caps=None):
        caps = self.caps if caps is None else caps
        return feature in caps or (not caps and feature == "tools")  # unknown: assume tools work

    def system_prompt(self, caps=None):
        parts = [f"Today is {datetime.date.today():%B %d, %Y}."]
        if self.can("tools", caps):
            parts.append(
                "You have tools: web_search for finding things, web_fetch for reading a page in "
                "full, get_weather for live weather and calculate for math. Use them for anything "
                "current, recent or that you are not sure about, and always use calculate for "
                "arithmetic. Otherwise answer from your own knowledge. When you use web results, "
                "mention the source URLs.")
        parts.append("Reply in plain text only. Never use markdown: no asterisks, no pound-sign "
                     "headings, no bullet symbols, no tables, no backticks. Write in short normal paragraphs.")
        mem = storage.memories()
        if mem:
            parts.append("Things the user asked you to remember:\n" + "\n".join(f"- {m}" for m in mem))
        if self.settings["system"]:
            parts.append("Extra instructions from the user: " + self.settings["system"])
        return "\n\n".join(parts)

    def refresh_system(self):
        self.messages[0] = {"role": "system", "content": self.system_prompt()}

    def set_model(self, name):
        self.settings["model"] = name
        self.caps = self.backend.caps(name)
        self.refresh_system()

    # ---------- saving and loading ----------

    def save(self):
        if not any(m["role"] == "user" for m in self.messages[1:]):
            return
        if not self.chat_id:
            self.chat_id = storage.new_chat_id()
        storage.save_chat(self.chat_id, self.title, self.settings["model"], self.messages[1:])

    def load(self, chat_id):
        data = storage.load_chat(chat_id)
        self.new()
        self.chat_id, self.title = chat_id, data.get("title", "")
        self.messages += data["messages"]
        replies = [m for m in data["messages"] if m["role"] == "assistant" and m.get("content")]
        self.last_answer = replies[-1]["content"] if replies else ""
        return data

    # ---------- attachments ----------

    def _attach_limit(self):
        return int(self.settings["ctx"] * ATTACH_SHARE * context.CHARS_PER_TOKEN)

    def attach_file(self, path):
        name, text, note = read_file(path, self._attach_limit())
        self.pending.append({"kind": "file", "name": name, "text": text})
        return name, note

    def attach_text(self, name, text):
        self.pending.append({"kind": "file", "name": name, "text": fit_text(text, self._attach_limit())[0]})

    def attach_image(self, path):
        name, data = read_image(path)
        self.pending.append({"kind": "image", "name": name, "data": data})
        return name

    def _user_message(self, question):
        parts, images = [], []
        for item in self.pending:
            if item["kind"] == "file":
                parts.append(f"Contents of the file {item['name']}:\n<<<\n{item['text']}\n>>>")
            else:
                images.append(item["data"])
        self.pending = []
        msg = {"role": "user", "content": "\n\n".join(parts + [question])}
        if images:
            msg["images"] = images
        return msg

    def _vision_model(self):
        """Model to use for an image when the main one can't read images, or None."""
        name = self.settings.get("vision_model")
        if name:
            return name
        for m in self.backend.models():  # look for one that can, and remember it
            if "vision" in self.backend.caps(m["name"]):
                self.settings["vision_model"] = m["name"]
                storage.save_settings(self.settings)
                return m["name"]
        return None

    # ---------- context ----------

    def tool_schemas(self, caps=None):
        return tools.schemas() if self.can("tools", caps) else None

    def context_tokens(self):
        return context.estimate(self.messages, self.tool_schemas())

    def fit_context(self):
        """Make sure the conversation fits before sending it."""
        limit = context.budget(self.settings["ctx"])
        if self.context_tokens() > limit:
            self.compact()
        if self.context_tokens() > limit:
            self._trim(limit)

    def compact(self):
        """Summarize everything except the last few exchanges. Returns True if anything changed."""
        old, recent = context.split(self.messages[1:])
        if not old:
            return False
        max_chars = self._attach_limit()
        try:
            summary = self.backend.complete(self.settings["model"], [
                {"role": "system", "content": context.SUMMARY_PROMPT},
                {"role": "user", "content": context.transcript(old, max_chars)}], self.settings["ctx"])
        except BackendError:
            summary = ""
        if summary.strip():
            self.messages = [self.messages[0],
                             {"role": "user", "content": f"{context.SUMMARY_TAG}\n{summary.strip()}"},
                             {"role": "assistant", "content": "Got it, I'll keep that in mind."}] + recent
            self.ui.on_notice(f"context was filling up, so {len(old)} older messages were summarized")
        else:
            self.messages = [self.messages[0]] + recent
            self.ui.on_notice(f"context was full, so {len(old)} older messages were dropped")
        return True

    def _trim(self, limit):
        """Last resort: drop whole old exchanges, then shorten the biggest message."""
        while self.context_tokens() > limit:
            starts = context.turn_starts(self.messages[1:])
            if len(starts) < 2:
                break
            self.messages = [self.messages[0]] + self.messages[1 + starts[1]:]
        excess = self.context_tokens() - limit
        if excess > 0:
            biggest = max(self.messages[1:], key=lambda m: len(m.get("content") or ""))
            keep = max(200, len(biggest["content"]) - excess * context.CHARS_PER_TOKEN)
            biggest["content"] = biggest["content"][:keep] + "\n[...cut to fit the context window...]"
            self.ui.on_notice("one message was too long for the context window, so it was cut. "
                              "Raise /ctx to fit more")

    # ---------- asking ----------

    def ask(self, question, force_search=False):
        if not self.title:
            self.title = " ".join(question.split())[:60]
        msg = self._user_message(question)
        model, caps = self.settings["model"], self.caps

        if msg.get("images") and not self.can("vision"):
            vision = self._vision_model()
            if vision:
                model, caps = vision, self.backend.caps(vision)
                self.ui.on_notice(f"using {vision} for this message, since {self.settings['model']} "
                                  "can't read images")
            else:
                msg.pop("images")
                msg["content"] = "[an image was attached but no installed model can read images] " + msg["content"]
                self.ui.on_notice("no installed model can read images, so the image was left out. "
                                  "Try: /model gemma4:12b")

        if force_search and not self.can("tools", caps):
            # the model can't use tools, so put the results straight into the question
            msg["content"] = f"Web search results:\n{tools.web_search(question)}\n\n{msg['content']}"
            self.ui.on_tool("searching", question)
            self.messages.append(msg)
        else:
            self.messages.append(msg)
            if force_search:  # run the search ourselves, as if the model had asked for it
                call = {"function": {"name": "web_search", "arguments": {"query": question}}}
                self.messages.append({"role": "assistant", "content": "", "tool_calls": [call]})
                self.messages.append(self._run_tool(call))

        try:
            for _ in range(MAX_TOOL_ROUNDS + 1):
                self.fit_context()
                text, calls, stats = self._stream(model, caps)
                reply = {"role": "assistant", "content": text}
                if calls:
                    reply["tool_calls"] = calls
                self.messages.append(reply)
                self._partial = ""  # it's saved now; don't add it again if stopped later
                if text:
                    self.last_answer = text
                if not calls:
                    self.ui.on_reply_end(stats)
                    break
                for call in calls:
                    self.messages.append(self._run_tool(call))
        except KeyboardInterrupt:
            if self._partial:  # keep what it wrote so far, so follow-ups still make sense
                self.messages.append({"role": "assistant", "content": self._partial})
                self.last_answer = self._partial
            self._close_open_calls()
            self.ui.on_stopped()
        except BackendError as e:
            self._close_open_calls()
            self.ui.on_notice(f"error from Ollama: {e}")
        finally:
            if model != self.settings["model"] and msg.get("images"):
                # later turns go back to the main model, which can't read the image
                msg.pop("images")
                msg["content"] = "[image attached] " + msg["content"]
            if self.autosave:
                self.save()

    def _stream(self, model, caps):
        self._partial = ""
        text, calls, stats = "", [], {}
        think = self.settings["think"] if self.can("thinking", caps) else None
        if model != self.settings["model"]:
            self.messages[0] = {"role": "system", "content": self.system_prompt(caps)}
        stream = self.backend.chat(model, self.messages, self.settings["ctx"],
                                   tools=self.tool_schemas(caps), think=think)
        try:
            with closing(stream):
                for event in stream:
                    if event["type"] == "thinking":
                        self.ui.on_thinking(event["text"])
                    elif event["type"] == "token":
                        text += event["text"]
                        self._partial = text  # record before showing, so a stop keeps what you saw
                        self.ui.on_token(event["text"])
                    elif event["type"] == "tool_calls":
                        calls += event["calls"]
                    elif event["type"] == "done":
                        stats = event["stats"]
        finally:
            if model != self.settings["model"]:
                self.refresh_system()
        return text, calls, stats

    def _run_tool(self, call):
        fn = call.get("function", {})
        name, args = fn.get("name"), fn.get("arguments") or {}
        found = tools.REGISTRY.get(name)
        if not found:
            result = f"Unknown tool {name}"
        else:
            value = str(args.get(next(iter(found.params)), ""))
            self.ui.on_tool(found.label, value)
            result = found.func(value)
        limit = int(self.settings["ctx"] * TOOL_RESULT_SHARE * context.CHARS_PER_TOKEN)
        if len(result) > limit:
            result = result[:limit] + "\n[...cut to fit the context window...]"
        return {"role": "tool", "tool_name": name or "", "content": result}

    def _close_open_calls(self):
        """If we stopped while tools were running, mark the unfinished ones as cancelled,
        so every tool request in the history has a result."""
        for i in range(len(self.messages) - 1, 0, -1):
            m = self.messages[i]
            if m["role"] == "assistant" and m.get("tool_calls"):
                answered = sum(1 for later in self.messages[i + 1:] if later["role"] == "tool")
                for call in m["tool_calls"][answered:]:
                    self.messages.append({"role": "tool", "content": "Cancelled by the user.",
                                          "tool_name": call.get("function", {}).get("name", "")})
                return
            if m["role"] == "user":
                return
