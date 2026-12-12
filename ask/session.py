"""The agent itself: one conversation with a model, its tools and its context.

Session never prints. It reports what happens to a UI object (on_token, on_tool, ...),
so the same core can drive the terminal, a chat bot or a web page.
"""
import datetime, os, re
from contextlib import closing

from . import context, docs, pdf, storage, tools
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


EFFORTS = ("auto", "on", "off", "low", "medium", "high", "extra")  # everything the setting can hold
LEVELS = ("off", "low", "medium", "high", "extra")   # for models with thinking levels
ON_OFF = ("off", "on")                               # for models that only switch it on or off


def normalize_think(choice, options):
    """Fit what the user typed to what the model offers: 'high' on an on/off model means on,
    'on' on a model with levels means its default level."""
    if options == ON_OFF:
        return choice if choice in ("off", "auto") else "on"
    if options == LEVELS and choice == "on":
        return "auto"
    return choice


def ollama_think(effort, model):
    """Ollama's think option: most models only switch thinking on or off, but gpt-oss takes levels."""
    if effort in ("auto", "off"):
        return False
    if "gpt-oss" in model:
        return {"extra": "high"}.get(effort, effort)
    return True


def repair_text(text):
    """Undo text garbled by reading UTF-8 as Latin-1 (° saved as Â°), from ask 0.6.0's engine bug."""
    if not isinstance(text, str) or not re.search("[\u00c2-\u00f4][\u0080-\u00bf]", text):
        return text
    try:
        return text.encode("latin-1").decode("utf-8")
    except (UnicodeEncodeError, UnicodeDecodeError):
        return text  # not that kind of garbling, leave it alone


FORMAT_RULES = {
    "rich": ("Formatting: your replies are shown in a terminal that renders markdown and LaTeX. Use "
             "markdown where it helps: short headings, bold for key terms, lists, tables and fenced code "
             "blocks with the language named. Write math in LaTeX, $...$ inline or $$...$$ on its own "
             "line. This replaces any earlier instruction to avoid markdown or formatting, but still "
             "follow the user's wishes about length and tone."),
    "plain": ("Reply in plain text only. Never use markdown: no asterisks, no pound-sign headings, no "
              "bullet symbols, no tables, no backticks. Write in short normal paragraphs."),
}


class Session:
    def __init__(self, backend, settings, ui=None, autosave=False):
        self.backend = backend
        self.settings = settings
        self.ui = ui or UI()
        self.autosave = autosave
        self.caps = backend.caps(settings["model"])
        self.library = docs.Library()
        self.new()

    # ---------- conversation state ----------

    def new(self):
        self.chat_id, self.title, self.pending, self.last_answer = None, "", [], ""
        self.notes = []  # changes from the user's commands, told to the model with their next message
        self.made = []   # files the model made in this chat
        self._partial = ""
        self.messages = [{"role": "system", "content": self.system_prompt()}]

    def can(self, feature, caps=None):
        caps = self.caps if caps is None else caps
        return feature in caps or (not caps and feature == "tools")  # unknown: assume tools work

    def system_prompt(self, caps=None):
        name = self.settings["model"].rpartition("@")[0] or self.settings["model"]
        parts = [f"Today is {datetime.date.today():%B %d, %Y}.",
                 f"You are the model {name}, running locally on the user's own computer through a "
                 "command-line tool called ask, not on a company's cloud servers."]
        parts.append(self._abilities(caps))
        mem = storage.memories()
        if mem:
            parts.append("Things the user asked you to remember:\n" + "\n".join(f"- {m}" for m in mem))
        if self.settings["system"]:
            parts.append("Extra instructions from the user: " + self.settings["system"])
        parts.append(FORMAT_RULES.get(self.settings.get("format"), FORMAT_RULES["plain"]))
        return "\n\n".join(parts)

    def _abilities(self, caps):
        """What the model can and can't do in this session, rebuilt from the current state."""
        lines = ["What you can do in ask right now:"]
        schemas = self.tool_schemas(caps)
        if schemas:
            names = ", ".join(s["function"]["name"] for s in schemas)
            lines.append(f"- Tools you can call: {names}. Use web_search and web_fetch for anything current, "
                         "recent or that you are not sure about, get_weather for weather, and always calculate "
                         "for arithmetic. Mention the source URLs when you use web results.")
        else:
            lines.append("- This model can't call tools here. ask may add web results or passages from the "
                         "user's files to their message for you.")
        if schemas and pdf.available():
            lines.append(f"- create_pdf makes a typeset PDF from markdown and saves it to {self.outputs_folder()}. "
                         "Use it when the user asks for a PDF, handout, cheat sheet, report or notes to keep. "
                         "Afterwards say what's in it and where it is, without pasting the whole document.")
        lines.append(self._folder_prompt(caps))
        vision = self.can("vision", caps)
        lines.append("- Files the user attaches with /file arrive inside their message as text, marked "
                     "'Contents of the file ...'. Images from /img " +
                     ("are shown to you directly." if vision else "go to a separate model that can see (if one is installed), since you can't."))
        lines.append("- You can't save memories yourself; the user saves them with /remember, and they're "
                     "listed below. You can't run code, open files on the computer or see the screen.")
        lines.append("- Commands the user can type, worth suggesting when they'd help: /search QUESTION, "
                     "/use FOLDER (let you search a folder of their files), /file PATH, /img PATH, "
                     "/remember TEXT, /think (how much you think first), /model NAME, /new.")
        lines.append("Only claim abilities listed here, and don't deny the ones that are. If an earlier "
                     "message in this chat describes different abilities, this list is the current truth.")
        return "\n".join(lines)

    def _folder_prompt(self, caps):
        path = self.folder_path()
        if not path:
            library = self.settings.get("library")
            folders = docs.subfolders(library) if library else []
            if folders:
                return (f"- The user keeps documents in folders named {', '.join(folders[:20])}, but none is "
                        "open, so you can't read them now. If a question needs them, suggest /use NAME.")
            return "- No folder of the user's documents is open, so you can't read their files."
        files, _ = docs.scan(path)
        listing = "\n".join(f"  - {f}" for f in files[:40])
        if len(files) > 40:
            listing += f"\n  - ...and {len(files) - 40} more"
        if self.can("tools", caps):
            how = ("Use search_docs to look things up in them whenever a question could be about "
                   "their course material or these files.")
        else:
            how = "Passages from these files that match each question are added to the question."
        return (f"- The user's folder {docs.display_name(self.settings)} is open to you, with these "
                f"files:\n{listing or '(none yet)'}\n  {how} Say which file and page your answer comes "
                "from. If the files don't cover something, say so before answering from general knowledge.")

    def refresh_system(self):
        self.messages[0] = {"role": "system", "content": self.system_prompt()}

    def set_model(self, name):
        self._prepare(name)  # e.g. start its server; if that fails, nothing changes
        if name != self.settings["model"]:
            self.note(f"the user switched models from {self.settings['model']} to {name}, so earlier "
                      "replies in this chat were written by the other model")
        self.settings["model"] = name
        self.caps = self.backend.caps(name)
        self.refresh_system()

    def note(self, text):
        """Tell the model about a change the user made, with their next message."""
        if any(m["role"] == "user" for m in self.messages[1:]):  # a fresh chat needs no history notes
            self.notes.append(text)

    def _prepare(self, model):
        """Let the backend make room on the GPU (start or stop servers), reporting what it did."""
        prepare = getattr(self.backend, "prepare", None)
        if prepare:
            for note in prepare(model):
                self.ui.on_notice(note)

    def think_options(self):
        """What /think offers for the current model: LEVELS, ON_OFF, () if it can't think,
        or None if its server fixes the level itself."""
        model = self.settings["model"]
        engine, _ = getattr(self.backend, "split", lambda m: (None, m))(model)
        if engine:
            return None if engine.config.get("no_effort") else LEVELS
        if not self.can("thinking"):
            return ()
        return LEVELS if "gpt-oss" in model else ON_OFF

    def ctx(self):
        """Context length to use: your setting, capped at what the model's server allows."""
        limit = getattr(self.backend, "context_limit", lambda m: None)(self.settings["model"])
        return min(self.settings["ctx"], limit) if limit else self.settings["ctx"]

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
        self.chat_id, self.title = chat_id, repair_text(data.get("title", ""))
        for m in data["messages"]:
            m["content"] = repair_text(m.get("content", ""))
        self.messages += data["messages"]
        replies = [m for m in data["messages"] if m["role"] == "assistant" and m.get("content")]
        self.last_answer = replies[-1]["content"] if replies else ""
        return data

    # ---------- attachments ----------

    def _attach_limit(self):
        return int(self.ctx() * ATTACH_SHARE * context.CHARS_PER_TOKEN)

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
        if self.notes:
            parts.insert(0, "[ask: since your last reply, " + "; ".join(self.notes) + ".]")
            self.notes = []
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

    # ---------- document folder ----------

    def folder_path(self):
        path = docs.resolve(self.settings)
        return path if path and os.path.isdir(path) else None

    def use_folder(self, name, on_progress=None):
        """Let the model search a folder of documents ('off' for none). If the whole folder
        fits in the context, it's also attached to the next message. Returns a summary or None."""
        had = self.folder_path() and docs.display_name(self.settings)
        self.settings["folder"] = docs.find_folder(self.settings, name)
        self.pending = [p for p in self.pending if not p.get("from_folder")]
        path = self.folder_path()
        if not path:
            if had:
                self.note(f"the user closed their folder {had}, so you can no longer search their files "
                          "(earlier search results in this chat did come from it)")
            self.refresh_system()
            return None
        self.note(f"the user opened their folder {docs.display_name(self.settings)} for you to search")
        self.library.refresh(path, on_progress)
        total = self.library.total_chars()
        loaded = 0 < total <= self._attach_limit()
        if loaded:
            for rel in sorted(self.library.files):
                self.pending.append({"kind": "file", "name": rel, "from_folder": True,
                                     "text": self.library.full_text(rel)})
        self.refresh_system()
        return {"name": docs.display_name(self.settings), "path": path,
                "files": len(self.library.files), "tokens": total // context.CHARS_PER_TOKEN,
                "loaded": loaded, "problems": dict(self.library.problems),
                "other": list(self.library.other)}

    def search_docs(self, query, k=5):
        """Best matching passages from the folder in use."""
        path = self.folder_path()
        if not path:
            return []
        self.library.refresh(path)
        return self.library.search(query, k)

    def _docs_tool(self, query):
        return docs.format_results(self.search_docs(query), docs.display_name(self.settings), query)

    # ---------- context ----------

    def tool_schemas(self, caps=None):
        if not self.can("tools", caps):
            return None
        schemas = tools.schemas()
        if self.folder_path():
            schemas.append(docs.SEARCH_TOOL.schema())
        if pdf.available():
            schemas.append(pdf.PDF_TOOL.schema())
        return schemas

    def outputs_folder(self):
        """Where files the model makes are saved: your setting, an outputs folder in your
        library (so it shows up on your other computers through the share), or ~/ask-files."""
        if self.settings.get("outputs"):
            return os.path.expanduser(self.settings["outputs"])
        if self.settings.get("library") and os.path.isdir(self.settings["library"]):
            return os.path.join(self.settings["library"], "outputs")
        return os.path.expanduser("~/ask-files")

    def _pdf_tool(self, title, content):
        model = self.settings["model"]
        try:
            path, pages = pdf.make_pdf(title, content, self.outputs_folder(), model.rpartition("@")[0] or model,
                                       self.settings.get("pdf_style", "minimal"))
        except (OSError, RuntimeError) as e:
            return f"Couldn't make the PDF: {e}"
        self.made.append(path)
        return f"Saved the PDF ({pages} page{'s' * (pages != 1)}) to {path}"

    def context_tokens(self):
        return context.estimate(self.messages, self.tool_schemas())

    def fit_context(self):
        """Make sure the conversation fits before sending it."""
        limit = context.budget(self.ctx())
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
                {"role": "user", "content": context.transcript(old, max_chars)}], self.ctx())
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
        self.refresh_system()  # so format, memories, folder and the date are always current
        if not self.title:
            self.title = " ".join(question.split())[:60]
        whole_folder = any(p.get("from_folder") for p in self.pending)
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

        if self.folder_path() and not whole_folder and not self.can("tools", caps):
            # the model can't search the folder itself, so add the best matches to the question
            self.ui.on_tool(docs.SEARCH_TOOL.label, question)
            msg["content"] = f"Passages from the user's files that may help:\n{self._docs_tool(question)}\n\n" \
                             + msg["content"]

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
            self.ui.on_notice(f"error: {e}")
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
        think = ollama_think(self.settings["effort"], model) if self.can("thinking", caps) else None
        extra = {"effort": self.settings["effort"]} if getattr(self.backend, "takes_effort", False) else {}
        self._prepare(model)
        if model != self.settings["model"]:
            self.messages[0] = {"role": "system", "content": self.system_prompt(caps)}
        stream = self.backend.chat(model, self.messages, self.ctx(),
                                   tools=self.tool_schemas(caps), think=think, **extra)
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
                    elif event["type"] == "notice":
                        self.ui.on_notice(event["text"])
        finally:
            if model != self.settings["model"]:
                self.refresh_system()
        return text, calls, stats

    def _run_tool(self, call):
        fn = call.get("function", {})
        name, args = fn.get("name"), fn.get("arguments") or {}
        if name == docs.SEARCH_TOOL.name and self.folder_path():
            found, func = docs.SEARCH_TOOL, self._docs_tool
        elif name == pdf.PDF_TOOL.name and pdf.available():
            found, func = pdf.PDF_TOOL, self._pdf_tool
        else:
            found = tools.REGISTRY.get(name)
            func = found.func if found else None
        if not found:
            result = f"Unknown tool {name}"
        else:
            values = [str(args.get(p, "")) for p in found.params]
            self.ui.on_tool(found.label, values[0])
            result = func(*values)
        limit = int(self.ctx() * TOOL_RESULT_SHARE * context.CHARS_PER_TOKEN)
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
