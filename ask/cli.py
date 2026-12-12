"""The terminal front end: argument parsing, the chat prompt, slash commands and display."""
import argparse, base64, datetime, os, readline, select, shlex, signal, sys, termios, threading, tty  # noqa: F401 (readline enables line editing)

import requests

import re

from . import __version__, context, docs, render, storage

from .backend import BackendError, Engine, Router
from .session import EFFORTS, LEVELS, ON_OFF, UI, Session, normalize_think

# ---------- colours ----------
# Standard terminal colour codes. Turned off when output isn't a terminal (pipes, files,
# tests) or when NO_COLOR is set, the common convention for "no colours please".
STYLES = {"dim": "2", "bold": "1", "italic": "3", "red": "31", "green": "32",
          "yellow": "33", "blue": "34", "magenta": "35", "cyan": "36"}
COLOR = None  # None means automatic; True or False forces it


def color_on():
    """Checked every time, so output that's redirected (to a file, a pipe or a test) stays plain."""
    if COLOR is not None:
        return COLOR
    return sys.stdout.isatty() and not os.getenv("NO_COLOR")


def paint(text, *styles):
    if not styles or not color_on():
        return text
    codes = ";".join(STYLES[s] for s in styles)
    return f"\033[{codes}m{text}\033[0m"


def prompt_text():
    # \001 and \002 tell readline the colour codes take no space, so editing the line works
    if not color_on():
        return ">>> "
    return "\001\033[1;36m\002>>>\001\033[0m\002 "
OLLAMA_URL = os.getenv("OLLAMA_URL", "http://127.0.0.1:11434")

USAGE = """\
  ask                        start a chat
  ask "question"             ask one question and exit
  ask -s "question"          always search the web first
  ask -f notes.pdf "..."     attach a file (repeat -f for more)
  ask -i photo.png "..."     attach an image
  ask -m MODEL ...           use a specific model this time
  ask -t high "question"     think harder this time (on/off, or low to extra)
  ask -c                     continue your last chat
  ask -u MECH260 "..."       let the model search a folder of your files
  cmd | ask "question"       ask about piped text

Press Esc (or Ctrl+C) while the model is writing to stop it."""


# ---------- display ----------

def format_stats(stats):
    """One-line speed summary from Ollama's final message."""
    tokens, ns = stats.get("eval_count"), stats.get("eval_duration")
    if not tokens or not ns:
        return ""
    parts = [f"{tokens} tokens", f"{tokens / (ns / 1e9):.1f} tok/s"]
    load = stats.get("load_duration", 0) / 1e9
    if load >= 1:
        parts.append(f"model load {load:.1f}s")
    return paint(f"[{' · '.join(parts)}]", "dim")


class TerminalUI(UI):
    """Shows the session's events in the terminal."""

    def __init__(self, settings):
        self.settings = settings
        self.mode = None      # what's currently being printed: None, "think" or "text"
        self.markdown = None  # the reply being rendered, in rich mode

    def _rich(self):
        return self.settings.get("format") == "rich" and render.available() and sys.stdout.isatty()

    def _end_line(self):
        if self.mode == "think":
            print("\033[0m" if color_on() else "")
        elif self.mode == "text":
            if self.markdown:
                self.markdown.finish()
                self.markdown = None
            else:
                print()
        self.mode = None

    def on_thinking(self, text):
        if self.mode != "think":
            self._end_line()
            print(("\033[2;3m" if color_on() else "") + "[thinking] ", end="")
            self.mode = "think"
        print(text, end="", flush=True)

    def on_token(self, text):
        if self.mode == "think":
            print(("\033[0m" if color_on() else "") + "\n")
        self.mode = "text"
        if self._rich():
            if self.markdown is None:
                self.markdown = render.MarkdownStream(color=color_on())
            self.markdown.add(text)
        else:
            print(text, end="", flush=True)

    def on_tool(self, label, value):
        self._end_line()
        print(paint(f"[{label}: {value}]", "yellow"), flush=True)

    def on_reply_end(self, stats):
        self._end_line()
        if self.settings["stats"] and format_stats(stats):
            print(format_stats(stats))

    def on_notice(self, text):
        self._end_line()
        style = ("red",) if text.startswith("error") else ("dim",)
        print(paint(f"[{text}]", *style))

    def on_stopped(self):
        self._end_line()
        print(paint("[stopped]", "yellow"))


def copy_to_clipboard(text):
    """OSC 52: asks your terminal to put text on its clipboard. Works over SSH in most
    modern terminals (Windows Terminal, iTerm2 with clipboard access allowed, kitty...)."""
    sys.stdout.write("\033]52;c;" + base64.b64encode(text.encode()).decode() + "\a")
    sys.stdout.flush()


# ---------- Esc to cancel ----------

class EscWatcher:
    """While the model is writing, watch the keyboard and call on_esc() if Esc is pressed."""

    def __init__(self, on_esc):
        self.on_esc = on_esc
        self._stop = threading.Event()
        self.active = sys.stdin.isatty()

    def __enter__(self):
        if self.active:
            self.fd = sys.stdin.fileno()
            self.old = termios.tcgetattr(self.fd)
            tty.setcbreak(self.fd)  # read keys instantly, without waiting for Enter
            self.thread = threading.Thread(target=self._watch, daemon=True)
            self.thread.start()
        return self

    def _watch(self):
        while not self._stop.is_set():
            if not select.select([self.fd], [], [], 0.1)[0]:
                continue
            if os.read(self.fd, 1) != b"\x1b":
                continue
            # arrow keys also start with Esc, followed by more bytes; ignore those
            if select.select([self.fd], [], [], 0.05)[0]:
                os.read(self.fd, 16)
                continue
            self.on_esc()
            return

    def __exit__(self, *exc):
        if self.active:
            self._stop.set()
            self.thread.join()
            termios.tcflush(self.fd, termios.TCIFLUSH)  # drop leftover keypresses
            termios.tcsetattr(self.fd, termios.TCSADRAIN, self.old)
        return False


def ask_with_cancel(session, question, force_search=False):
    """Esc sends us a Ctrl+C, which the session treats as 'stop answering'."""
    try:
        with EscWatcher(on_esc=lambda: os.kill(os.getpid(), signal.SIGINT)):
            session.ask(question, force_search=force_search)
    except KeyboardInterrupt:  # Esc pressed just as the answer finished
        pass


# ---------- the app and its commands ----------

class App:
    def __init__(self, session, overrides=None):
        self.session = session
        self.listing = []                 # chat ids, in the order /chats showed them
        self.overrides = overrides or {}  # settings changed for this run only (-m, -e)

    @property
    def settings(self):
        return self.session.settings

    def save_settings(self):
        data = dict(self.settings)
        data.update(self.overrides)  # don't save one-run choices as permanent
        storage.save_settings(data)

    def pick_chat(self, number):
        if not self.listing:
            self.listing = [cid for cid, _ in storage.list_chats()]
        i = int(number) - 1
        if not 0 <= i < len(self.listing):
            raise IndexError(f"there's no chat number {number}, see /chats")
        return self.listing[i]


COMMANDS = {}


def command(name, usage, description, needs_arg=False):
    def register(func):
        COMMANDS[name] = (func, usage, description, needs_arg)
        return func
    return register


ALIASES = {"/s": "/search", "/effort": "/think"}  # short or other names that still work


def confirm(question):
    return input(f"{question} [y/N] ").strip().lower() == "y"


@command("/search", "QUESTION", "search the web first, then answer (short: /s)", needs_arg=True)
def cmd_search(app, arg):
    ask_with_cancel(app.session, arg, force_search=True)


@command("/file", "PATH", "attach a text, PDF, Word or slides file to your next message", needs_arg=True)
def cmd_file(app, arg):
    name, note = app.session.attach_file(arg)
    print(paint(f"attached {name} ({note}).", "green"), "Now ask your question.")


@command("/img", "PATH", "attach an image to your next message", needs_arg=True)
def cmd_img(app, arg):
    print(paint(f"attached {app.session.attach_image(arg)}.", "green"), "Now ask your question.")


def _toggle(app, key, arg, label):
    if arg not in ("on", "off", ""):
        print(f"use on or off")
        return
    app.settings[key] = (not app.settings[key]) if arg == "" else arg == "on"
    app.overrides.pop(key, None)
    app.save_settings()
    print(f"{label} " + (paint("on", "green") if app.settings[key] else paint("off", "dim")))


def _list_folders(app):
    library, current = app.settings["library"], app.settings["folder"]
    folders = docs.subfolders(library)
    if not folders:
        print(paint("  (nothing in it yet: drag some folders in)", "dim"))
    for i, name in enumerate(folders, 1):
        count = len(docs.scan(os.path.join(library, name))[0])
        mark = paint("  <- in use", "green") if name == current else ""
        print(f"  {i:>2}. {name}  " + paint(f"{count} file{'s' * (count != 1)}", "dim") + mark)


@command("/library", "[PATH]", "show or set the folder that holds your folders of documents")
def cmd_library(app, arg):
    if arg:
        path = os.path.abspath(os.path.expanduser(arg))
        if not os.path.isdir(path):
            raise RuntimeError(f"{path} isn't a folder. Make it first, e.g. mkdir -p {path}")
        app.settings["library"] = path
        app.save_settings()
    if not app.settings["library"]:
        print("no library folder yet. Set one with /library ~/school, then drop folders into it")
        return
    print(f"library: {app.settings['library']}")
    _list_folders(app)
    print(paint("pick one with /use NAME or /use NUMBER (/use all for everything)", "dim"))


def _show_progress(i, total, name):
    line = f"reading {i}/{total}: {name}"
    print("\r" + paint(f"{line[:70]:70}", "dim"), end="", flush=True)


@command("/use", "[FOLDER|all|off]", "let the model search a folder of your files")
def cmd_use(app, arg):
    if not arg:
        path = app.session.folder_path()
        print(f"in use: {docs.display_name(app.settings) if path else '(none)'}")
        if app.settings["library"]:
            print(f"library: {app.settings['library']}")
            _list_folders(app)
        print(paint("pick one with /use NAME or /use NUMBER, or stop with /use off", "dim"))
        return
    try:
        info = app.session.use_folder(arg, on_progress=_show_progress)
    finally:
        print("\r" + " " * 70 + "\r", end="")
    app.overrides.pop("folder", None)
    app.save_settings()
    if not info:
        print("the model won't search your files now")
        return
    print(paint(f"using {info['name']}: {info['files']} files, ~{info['tokens']:,} tokens of text", "green"))
    if info["loaded"]:
        print("it all fits, so it's attached to your next message. The model can also search it.")
    elif app.session.can("tools"):
        print("the model will search it when your questions need it.")
    else:
        print(f"{app.settings['model']} can't use tools, so matching passages are added to each question.")
    for rel, why in list(info["problems"].items())[:10]:
        print(paint(f"  couldn't read {rel}: {why}", "yellow"))
    if info["other"]:
        kinds = sorted({os.path.splitext(f)[1].lower() or "(no extension)" for f in info["other"]})
        print(paint(f"  skipped {len(info['other'])} other files ({', '.join(kinds[:6])}). "
                    "Save them as PDF or .docx to include them", "dim"))


@command("/find", "WORDS", "search the folder in use yourself and show the best matches", needs_arg=True)
def cmd_find(app, arg):
    if not app.session.folder_path():
        print("no folder in use. Pick one with /use")
        return
    results = app.session.search_docs(arg)
    if not results:
        print("no matches. Try other words")
    for p in results:
        snippet = " ".join(p.text.split())
        print(paint(p.where, "cyan") + "\n  " + paint(snippet[:300] + ("..." if len(snippet) > 300 else ""), "dim"))


def think_label(value, options):
    if value == "auto":
        return "off (default)" if options == ON_OFF else "the model's default"
    return value


@command("/pdf", "[minimal|classic]", "the look of PDFs the model makes")
def cmd_pdf(app, arg):
    from . import pdf
    if arg not in pdf.STYLES:
        print(f"PDF style is {app.settings['pdf_style']}. Switch with /pdf minimal or /pdf classic")
        print(paint("  minimal: like a new Word document. classic: serif text, coloured headings, "
                    "striped tables and page numbers", "dim"))
        return
    app.settings["pdf_style"] = arg
    app.save_settings()
    print(f"PDFs will use the {arg} style")


@command("/files", "[FOLDER]", "list the files the model made (PDFs), or set where they go")
def cmd_files(app, arg):
    if arg:
        path = os.path.abspath(os.path.expanduser(arg))
        os.makedirs(path, exist_ok=True)
        app.settings["outputs"] = path
        app.save_settings()
    folder = app.session.outputs_folder()
    print(f"made files go to {folder}")
    try:
        entries = sorted((e for e in os.scandir(folder) if e.is_file()), key=lambda e: -e.stat().st_mtime)
    except OSError:
        entries = []
    if not entries:
        print(paint("  nothing yet. Ask for one, e.g. \"make me a PDF cheat sheet of ...\"", "dim"))
    for e in entries[:15]:
        when = datetime.datetime.fromtimestamp(e.stat().st_mtime).strftime("%b %d %H:%M")
        print(f"  {e.name:50} " + paint(f"{e.stat().st_size / 1024:6.0f} KB  {when}", "dim"))
    library = app.settings.get("library")
    if library and os.path.abspath(folder).startswith(os.path.abspath(library)):
        print(paint("  open them from your laptop through the network share, in your library's "
                    f"{os.path.relpath(folder, library)} folder", "dim"))


@command("/think", "[LEVEL]", "how much the model thinks first (options depend on the model)")
def cmd_think(app, arg):
    model, options = app.settings["model"], app.session.think_options()
    if options == ():
        print(f"{model} can't think before answering. Models like Qwen3.8 and Qwen4 can")
        return
    if options is None:
        engine, _ = app.session.backend.split(model)
        print(f"{engine.name} sets the thinking level itself. Change it in its start command (/engine)")
        return
    if not arg:
        print(f"thinking: {think_label(app.settings['effort'], options)}")
        print(paint(f"  {model} takes /think {'|'.join(options)}"
                    + ("  (more thinking: better answers to hard questions, but slower)" if options == LEVELS else ""), "dim"))
        return
    if arg not in EFFORTS:
        raise RuntimeError(f"{model} takes /think {'|'.join(options)}")
    value = normalize_think(arg, options)
    app.settings["effort"] = value
    app.overrides.pop("effort", None)
    app.save_settings()
    note = ""
    if value != arg:
        note = (f" ({model} only has on or off)" if options == ON_OFF else f" ({model}'s default level)")
    print(f"thinking: {think_label(value, options)}{note}")


@command("/stats", "on|off", "show speed after each reply")
def cmd_stats(app, arg):
    _toggle(app, "stats", arg, "speed stats")


@command("/copy", "", "copy the last answer to your clipboard")
def cmd_copy(app, arg):
    if not app.session.last_answer:
        print("nothing to copy yet")
        return
    copy_to_clipboard(app.session.last_answer)
    print("copied (if nothing pastes, your terminal may block clipboard access)")


@command("/system", "TEXT|reset", "set or remove custom instructions for every chat")
def cmd_system(app, arg):
    if not arg:
        print(f"custom instructions: {app.settings['system'] or '(none)'}")
        return
    app.settings["system"] = "" if arg == "reset" else arg
    app.save_settings()
    app.session.note("the user removed their custom instructions" if arg == "reset" else
                     "the user changed their custom instructions (see the system message)")
    app.session.refresh_system()
    print("custom instructions removed" if arg == "reset" else
          "custom instructions saved, they apply to every chat until /system reset")


@command("/remember", "TEXT", "save a memory that applies to every chat", needs_arg=True)
def cmd_remember(app, arg):
    n = storage.remember(arg)
    app.session.note(f"the user saved a memory: {arg}")
    app.session.refresh_system()
    print(paint(f"remembered (memory {n})", "green"))


@command("/memory", "", "list memories")
def cmd_memory(app, arg):
    items = storage.memories()
    for n, m in enumerate(items, 1):
        print(paint(f"{n:3}.", "dim"), m)
    print("delete with /forget N or /forget all" if items else "no memories yet, add one with /remember")


@command("/forget", "N|all", "delete a memory, or all of them", needs_arg=True)
def cmd_forget(app, arg):
    if arg == "all" and not confirm("delete every memory?"):
        return
    removed = storage.forget(arg)
    app.session.note("the user deleted " + ("all their memories" if arg == "all" else f"the memory: {removed[0]}"))
    app.session.refresh_system()
    print(f"forgot {len(removed)} memor{'y' if len(removed) == 1 else 'ies'}")


@command("/chats", "", "list saved chats")
def cmd_chats(app, arg):
    chats = storage.list_chats()
    app.listing = [cid for cid, _ in chats]
    if not chats:
        print("no saved chats yet (chats save automatically after the first answer)")
        return
    for n, (cid, data) in enumerate(chats[:30], 1):
        when = data.get("updated", "")[:16].replace("T", " ")
        count = sum(1 for m in data.get("messages", []) if m["role"] == "user")
        mark = "*" if cid == app.session.chat_id else " "
        if cid == app.session.chat_id:  # the chat you're in
            print(paint(f"{mark}{n:3}. {when}  {count:3} msgs  {data.get('title', '')}", "bold", "cyan"))
        else:
            print(paint(f"{mark}{n:3}. {when}  {count:3} msgs ", "dim") + " " + data.get("title", ""))
    if len(chats) > 30:
        print(f"     ...and {len(chats) - 30} older")
    print("resume with /load N, delete with /delete N or /delete all")


@command("/load", "N", "resume a saved chat", needs_arg=True)
def cmd_load(app, arg):
    data = app.session.load(app.pick_chat(arg))
    print(paint("resumed:", "green"), data.get("title", ""))
    if app.session.last_answer:
        print(paint(f"last answer: {app.session.last_answer[:300]}", "dim"))


@command("/delete", "N|all", "delete a saved chat, or all of them", needs_arg=True)
def cmd_delete(app, arg):
    if arg == "all":
        chats = storage.list_chats()
        if chats and confirm(f"delete all {len(chats)} saved chats?"):
            for cid, _ in chats:
                storage.delete_chat(cid)
            app.listing, app.session.chat_id = [], None
            print(f"deleted {len(chats)} chats")
        return
    cid = app.pick_chat(arg)
    storage.delete_chat(cid)
    app.listing.remove(cid)
    if cid == app.session.chat_id:
        app.session.chat_id = None  # keep talking; it will save as a new chat
    print("deleted. The numbers have shifted, so check /chats before deleting more.")


@command("/new", "", "start a fresh chat")
def cmd_new(app, arg):
    app.session.new()
    print("started a new chat")




@command("/clear", "", "clear the screen, like Linux clear (the chat carries on; Ctrl+L works too)")
def cmd_clear(app, arg):
    if sys.stdout.isatty():
        print("\033[H\033[2J\033[3J", end="", flush=True)  # cursor home, wipe screen and scrollback


@command("/model", "[NAME]", "list models, or switch (downloads if needed)")
def cmd_model(app, arg):
    backend = app.session.backend
    if not arg:
        for m in backend.models():
            current = m["name"] in (app.settings["model"], app.settings["model"] + ":latest")
            if m.get("engine"):
                where = f"on {m['engine']}, " + ("running" if m["running"] else "starts when used")
            else:
                where = f"{m.get('size', 0) / 1e9:5.1f} GB"
            line = f" {'*' if current else ' '} {m['name']:55} {where}"
            print(paint(line, "bold", "cyan") if current else line)
        print("switch with /model NAME (any Ollama or hf.co/... name; new ones get downloaded)")
        return
    arg = getattr(backend, "resolve", lambda name: name)(arg)
    engine, _ = getattr(backend, "split", lambda name: (None, name))(arg)
    if engine and not backend.has_model(arg):
        raise RuntimeError(f"{engine.name} doesn't serve {arg.rpartition('@')[0]}. See /model for what it has")
    if not backend.has_model(arg):
        if not confirm(f"{arg} isn't downloaded. Download it now?"):
            return
        print(f"downloading {arg} ...")
        for p in backend.pull(arg):
            done, total, status = p.get("completed"), p.get("total"), p.get("status", "")
            if done and total:
                print(f"\r{status[:30]:30} {done / total:6.1%} of {total / 1e9:.1f} GB", end="", flush=True)
            else:
                print(f"\r{status[:60]:60}", end="", flush=True)
        print()
    app.session.set_model(arg)
    app.overrides.pop("model", None)
    app.save_settings()
    extras = [f for f in ("tools", "vision", "thinking") if app.session.can(f)]
    print("now using " + paint(arg, "bold", "cyan") + (f" (can use: {', '.join(extras)})" if extras else ""))
    if not app.session.can("tools"):
        print("  no tool calling: /search still works, but automatic search, reading, weather and math are off")


FORMAT_WORDS = re.compile(r"markdown|format|plain|simple|asterisk|\*\*|bold|bullet|heading", re.I)


@command("/format", "rich|plain", "rich: render markdown and math; plain: simple text only")
def cmd_format(app, arg):
    if arg not in ("rich", "plain"):
        print(f"format is {app.settings['format']}. Switch with /format rich or /format plain")
        return
    if arg == "rich" and not render.available():
        raise RuntimeError("rich formatting needs the rich package: ~/.ask-venv/bin/pip install rich")
    app.settings["format"] = arg
    app.session.note("the user switched to rich formatting, so markdown and LaTeX now render"
                     if arg == "rich" else "the user switched to plain text, so don't use markdown from now on")
    app.session.refresh_system()
    app.save_settings()
    if arg == "plain":
        print("plain text from now on: the model is told not to use markdown")
        return
    print("rich formatting on: the model may use headings, bold, lists, tables, code blocks and LaTeX "
          "math, and they're drawn properly")
    clashes = [(n, m) for n, m in enumerate(storage.memories(), 1) if FORMAT_WORDS.search(m)]
    for n, m in clashes:
        print(paint(f"  memory {n} may ask for plain replies: \"{m}\". Remove it with /forget {n}", "yellow"))
    if app.settings["system"] and FORMAT_WORDS.search(app.settings["system"]):
        print(paint(f"  your custom instructions mention formatting: \"{app.settings['system']}\". "
                    "Change them with /system TEXT or /system reset", "yellow"))


@command("/vision", "[NAME]", "model to use for images when the main one can't read them")
def cmd_vision(app, arg):
    if arg:
        app.settings["vision_model"] = arg
        app.save_settings()
    print(f"image model: {app.settings['vision_model'] or '(picked automatically)'}")


@command("/ctx", "N", "set the context length in tokens")
def cmd_ctx(app, arg):
    if not arg.isdigit():
        print(f"context length is {app.settings['ctx']}. Set it with /ctx 16384")
        return
    app.settings["ctx"] = int(arg)
    app.save_settings()
    print(f"context length set to {arg} (applies from your next message)")
    if app.session.ctx() < int(arg):
        print(f"  {app.settings['model']}'s server only allows {app.session.ctx()}, so that's what it gets")


@command("/context", "", "how full the context window is")
def cmd_context(app, arg):
    used, ctx = app.session.context_tokens(), app.session.ctx()
    print(f"~{used:,} of {ctx:,} tokens used ({used / ctx:.0%}). Older messages get summarized "
          f"automatically past ~{context.budget(ctx):,}.")


@command("/compact", "", "summarize older messages now to free up context")
def cmd_compact(app, arg):
    before = app.session.context_tokens()
    if app.session.compact():
        print(f"~{before:,} → ~{app.session.context_tokens():,} tokens")
    else:
        print("nothing to compact yet (the last few exchanges are always kept)")


@command("/ps", "", "loaded model and GPU usage")
def cmd_ps(app, arg):
    models = app.session.backend.loaded()
    if not models:
        print("nothing loaded right now (the model loads on your next message)")
    for m in models:
        if m.get("engine"):
            print(f"{m['name']}: running in {m['engine']}, context {m.get('context_length') or '?'}")
            continue
        size, vram = m.get("size", 0), m.get("size_vram", 0)
        gpu = vram / size * 100 if size else 0
        where = "100% GPU" if gpu >= 99.5 else f"{gpu:.0f}% GPU / {100 - gpu:.0f}% CPU (slower)"
        print(f"{m['name']}: {size / 1e9:.1f} GB loaded, {where}, "
              f"context {m.get('context_length', app.settings['ctx'])}")


@command("/engine", "[add|remove|start|stop] ...", "other model programs on this machine, e.g. Strata")
def cmd_engine(app, arg):
    words = shlex.split(arg)
    engines = app.settings["engines"]
    if not words:
        if not engines:
            print("no engines yet. Add one with:")
        for name, cfg in engines.items():
            engine = Engine(name, cfg)
            known, live = engine.models()
            state = paint("running", "green") if live else "off"
            print(f"  {name}  {cfg['url']}  {state}")
            for mid in known:
                print(f"    {mid}@{name}")
            for key in ("start", "stop"):
                if cfg.get(key):
                    print(paint(f"    {key}: {cfg[key]}", "dim"))
        print(paint('  /engine add NAME URL [--start "COMMAND"] [--stop "COMMAND"]\n'
                    "  /engine start NAME | stop NAME | remove NAME", "dim"))
        return
    action, rest = words[0], words[1:]
    if action == "add":
        if len(rest) < 2:
            raise RuntimeError('usage: /engine add NAME URL [--start "COMMAND"] [--stop "COMMAND"]')
        name, url, options = rest[0], rest[1], rest[2:]
        if "@" in name or "/" in name:
            raise RuntimeError("engine names can't contain @ or /")
        cfg = {"url": url, "models": engines.get(name, {}).get("models", {})}
        while options:
            flag = options.pop(0)
            if flag not in ("--start", "--stop", "--api-key") or not options:
                raise RuntimeError(f"didn't understand {flag}. Put commands in quotes after --start or --stop")
            cfg[flag[2:].replace("-", "_")] = options.pop(0)
        engines[name] = cfg
        known, live = Engine(name, cfg).models()
        app.save_settings()
        print(f"added {name}" + (f": serving {', '.join(f'{m}@{name}' for m in known)}" if live
                                 else " (not running right now; it's listed in /model once it has run)"))
        return
    if not rest or rest[0] not in engines:
        raise RuntimeError(f"no engine called {rest[0] if rest else '(none given)'}. See /engine")
    name = rest[0]
    engine = Engine(name, engines[name])
    if action == "remove":
        del engines[name]
        if app.settings["model"].endswith("@" + name):
            print(paint(f"you were using {app.settings['model']}. Pick another model with /model", "yellow"))
        app.save_settings()
        print(f"removed {name}")
    elif action == "start":
        if engine.running():
            print(f"{name} is already running")
        else:
            print(f"starting {name} ...")
            engine.start()
            app.save_settings()
            print(f"{name} is ready")
    elif action == "stop":
        if not engines[name].get("stop"):
            raise RuntimeError(f"ask doesn't know how to stop {name}. Add a --stop command with /engine add")
        engine.stop()
        print(f"stopped {name}")
    else:
        raise RuntimeError(f"unknown action {action}. Use add, remove, start or stop")


@command("/settings", "", "show all settings and where things are stored")
def cmd_settings(app, arg):
    s = app.settings
    print(f"model     {s['model']}  (can use: {', '.join(app.session.caps) or 'unknown'})")
    print(f"images    {s['vision_model'] or '(picked automatically)'}")
    print(f"context   {s['ctx']}")
    print(f"thinking  {think_label(s['effort'], app.session.think_options() or ON_OFF)}")
    print(f"stats     {'on' if s['stats'] else 'off'}")
    print(f"system    {s['system'] or '(none)'}")
    print(f"format    {s['format']}")
    print(f"engines   {', '.join(s['engines']) or '(none)'}")
    print(f"library   {s['library'] or '(none)'}")
    print(f"folder    {docs.display_name(s) if app.session.folder_path() else '(none)'}")
    print(f"memories  {len(storage.memories())}")
    print(f"files     {storage.config_file()}\n          {storage.data_dir()}\n          {storage.cache_dir()}")


@command("/help", "", "show this")
def cmd_help(app, arg):
    print(USAGE + "\n\n" + paint("Chat commands", "bold"))
    for name, (func, usage, description, _) in COMMANDS.items():
        print("  " + paint(f"{(name + ' ' + usage).strip():22}", "cyan") + f" {description}")
    print("  " + paint(f"{'/bye':22}", "cyan") + " quit")


def run_command(app, line):
    name, _, arg = line.partition(" ")
    arg = arg.strip()
    name = ALIASES.get(name, name)
    if name in ("/bye", "/exit", "/quit"):
        return False
    entry = COMMANDS.get(name)
    if not entry:
        print(paint("unknown command, try /help", "red"))
    elif entry[3] and not arg:
        print(paint(f"usage: {name} {entry[1]}", "red"))
    else:
        try:
            entry[0](app, arg)
        except requests.RequestException as e:
            print(paint(f"[can't reach Ollama: {e}]", "red"))
        except (BackendError, OSError, RuntimeError, ValueError, IndexError) as e:
            print(paint(f"[{e}]", "red"))
    return True


# ---------- main ----------

def parse_args(argv):
    p = argparse.ArgumentParser(prog="ask", description="Terminal agent harness for local LLMs.",
                                epilog=USAGE, formatter_class=argparse.RawDescriptionHelpFormatter)
    p.add_argument("question", nargs="*")
    p.add_argument("-s", "--search", action="store_true", help="always search the web first")
    p.add_argument("-m", "--model", help="use this model for this run only")
    p.add_argument("-f", "--file", action="append", default=[], help="attach a text, PDF, Word or slides file")
    p.add_argument("-i", "--image", action="append", default=[], help="attach an image")
    p.add_argument("-c", "--continue", dest="resume", action="store_true", help="continue your last chat")
    p.add_argument("-u", "--use", metavar="FOLDER", help="let the model search this folder of your files (this run)")
    p.add_argument("-t", "--think", nargs="?", const="on", choices=EFFORTS, metavar="LEVEL",
                   help="think first (this run): on, off, or low to extra on models with levels")
    p.add_argument("--version", action="version", version=f"ask {__version__}")
    return p.parse_args(argv)


def main(argv=None):
    args = parse_args(sys.argv[1:] if argv is None else argv)
    settings = storage.load_settings()
    overrides = {}
    if args.model:
        overrides["model"], settings["model"] = settings["model"], args.model
    if args.think:
        overrides["effort"], settings["effort"] = settings["effort"], args.think

    one_shot = bool(args.question)
    session = Session(Router(OLLAMA_URL, settings["engines"]), settings, TerminalUI(settings), autosave=not one_shot)
    app = App(session, overrides)

    try:
        if args.use:
            overrides["folder"] = settings["folder"]
            session.use_folder(args.use)
        for path in args.file:
            name, note = session.attach_file(path)
            print(paint(f"attached {name} ({note})", "dim"))
        for path in args.image:
            print(paint(f"attached {session.attach_image(path)}", "dim"))
        if one_shot and not sys.stdin.isatty():  # e.g. cat log.txt | ask "what's wrong?"
            piped = sys.stdin.read()
            if piped.strip():
                session.attach_text("piped input", piped)
    except (OSError, RuntimeError) as e:
        sys.exit(f"ask: {e}")

    if one_shot:
        ask_with_cancel(session, " ".join(args.question), force_search=args.search)
        return

    if args.resume:
        chats = storage.list_chats()
        if chats:
            print(f"resumed: {session.load(chats[0][0]).get('title', '')}")
        else:
            print("no saved chats yet, starting a new one")

    if settings["folder"] and not session.folder_path():
        print(paint(f"the folder {settings['folder']} is missing, so the model can't search it. "
                    "Pick another with /use", "yellow"))
    elif session.folder_path():
        print(paint("searching your folder ", "dim") + paint(docs.display_name(settings), "cyan"))
    print(paint("chatting with ", "dim") + paint(settings["model"], "bold", "cyan")
          + paint(f" (context {session.ctx()}" + (f", thinking {settings['effort']}" if settings["effort"] != "auto" else "")
                  + "). /help for commands.", "dim"))
    while True:
        try:
            line = input("\n" + prompt_text()).strip()
        except (EOFError, KeyboardInterrupt):
            print()
            break
        if not line:
            continue
        if line.startswith("/"):
            if not run_command(app, line):
                break
        else:
            ask_with_cancel(session, line)


if __name__ == "__main__":
    main()
