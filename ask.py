#!/usr/bin/env python3
"""ask: a terminal agent harness for local LLMs running in Ollama.

  ask                        start a chat
  ask "question"             ask one question and exit
  ask -s "question"          always search the web first
  ask -f notes.pdf "..."     attach a file (repeat -f for more)
  ask -i photo.png "..."     attach an image (needs a vision model)
  ask -m MODEL ...           use a specific model this time
  ask -c                     continue your last chat
  cmd | ask "question"       ask about piped text

Press Esc (or Ctrl+C) while the model is writing to stop it.

Chat commands
  /s QUESTION      force a web search          /file PATH     attach a file to your next message
  /img PATH        attach an image             /think on|off  let the model reason first
  /stats on|off    show speed after replies    /copy          copy the last answer
  /system TEXT     set custom instructions     /system reset  remove them
  /remember TEXT   save a memory               /memory        list memories
  /forget N|all    delete memories             /chats         list saved chats
  /load N          resume a saved chat         /delete N|all  delete saved chats
  /new             start a fresh chat          /model [NAME]  list or switch models
  /ctx N           set context length          /ps            loaded model and GPU usage
  /settings        show all settings           /help          show this
  /bye             quit
"""
import argparse, ast, base64, datetime, json, math, operator, os, readline, select, signal
import subprocess, sys, termios, threading, tty
import requests
from ddgs import DDGS

OLLAMA = os.getenv("OLLAMA_URL", "http://127.0.0.1:11434")
MAX_TOOL_ROUNDS = 5  # per question, so it can't loop forever
DIM, RESET = "\033[2m", "\033[0m"

STATE = {
    # saved between runs
    "model": "gemma-plain", "ctx": 8192, "think": False, "stats": True, "system": "",
    # this run only
    "caps": [], "chat_id": None, "title": "", "pending": [], "last_answer": "", "listing": [],
}
SAVED_SETTINGS = ("model", "ctx", "think", "stats", "system")


# ---------- where things are stored ----------

def config_file():
    base = os.getenv("XDG_CONFIG_HOME") or os.path.expanduser("~/.config")
    return os.path.join(base, "ask", "config.json")


def data_dir():
    base = os.getenv("XDG_DATA_HOME") or os.path.expanduser("~/.local/share")
    return os.path.join(base, "ask")


def chats_dir():
    return os.path.join(data_dir(), "chats")


def memory_file():
    return os.path.join(data_dir(), "memory.json")


def read_json(path, default):
    try:
        with open(path) as f:
            return json.load(f)
    except (OSError, ValueError):
        return default


def write_json(path, data):
    os.makedirs(os.path.dirname(path), exist_ok=True)
    tmp = path + ".tmp"
    with open(tmp, "w") as f:
        json.dump(data, f, indent=1)
    os.replace(tmp, path)  # write-then-rename, so a crash never leaves half a file


def load_config():
    saved = read_json(config_file(), {})
    STATE.update({k: v for k, v in saved.items() if k in SAVED_SETTINGS})
    if os.getenv("ASK_MODEL"):
        STATE["model"] = os.environ["ASK_MODEL"]


def save_config():
    write_json(config_file(), {k: STATE[k] for k in SAVED_SETTINGS})


# ---------- memory ----------

def memories():
    return read_json(memory_file(), [])


def remember(text):
    items = memories()
    items.append(text.strip())
    write_json(memory_file(), items)
    return len(items)


def forget(which):
    """which is a 1-based number or 'all'. Returns what was removed."""
    items = memories()
    if which == "all":
        write_json(memory_file(), [])
        return items
    i = int(which) - 1
    if not 0 <= i < len(items):
        raise IndexError(f"there's no memory number {which}")
    removed = items.pop(i)
    write_json(memory_file(), items)
    return [removed]


# ---------- saved chats ----------

def new_chat():
    STATE["chat_id"], STATE["title"], STATE["pending"] = None, "", []
    return [{"role": "system", "content": system_prompt()}]


def save_chat(messages):
    convo = messages[1:]  # the system prompt is rebuilt fresh each time
    if not any(m["role"] == "user" for m in convo):
        return
    now = datetime.datetime.now()
    if not STATE["chat_id"]:
        base = cid = now.strftime("%Y-%m-%d_%H-%M-%S")
        n = 2
        while os.path.exists(os.path.join(chats_dir(), cid + ".json")):
            cid, n = f"{base}-{n}", n + 1
        STATE["chat_id"] = cid
    path = os.path.join(chats_dir(), STATE["chat_id"] + ".json")
    old = read_json(path, {})
    stored = []
    for m in convo:  # don't store image data in chat files, just a note
        m = dict(m)
        if m.pop("images", None):
            m["content"] = "[image attached] " + m["content"]
        stored.append(m)
    write_json(path, {
        "title": old.get("title") or STATE["title"] or "untitled",
        "created": old.get("created") or now.isoformat(timespec="seconds"),
        "updated": now.isoformat(timespec="seconds"),
        "model": STATE["model"],
        "messages": stored,
    })


def list_chats():
    """Saved chats, newest first, as (id, data) pairs."""
    try:
        names = [n for n in os.listdir(chats_dir()) if n.endswith(".json")]
    except OSError:
        return []
    chats = [(n[:-5], read_json(os.path.join(chats_dir(), n), {})) for n in names]
    return sorted(chats, key=lambda c: c[1].get("updated", ""), reverse=True)


def pick_chat(number):
    if not STATE["listing"]:
        STATE["listing"] = [cid for cid, _ in list_chats()]
    listing = STATE["listing"]
    i = int(number) - 1
    if not 0 <= i < len(listing):
        raise IndexError(f"there's no chat number {number}, see /chats")
    return listing[i]


def load_chat(chat_id):
    data = read_json(os.path.join(chats_dir(), chat_id + ".json"), None)
    if data is None:
        raise FileNotFoundError(f"chat {chat_id} is missing")
    STATE["chat_id"], STATE["title"], STATE["pending"] = chat_id, data.get("title", ""), []
    replies = [m for m in data["messages"] if m["role"] == "assistant" and m.get("content")]
    STATE["last_answer"] = replies[-1]["content"] if replies else ""
    return [{"role": "system", "content": system_prompt()}] + data["messages"], data


def delete_chat(chat_id):
    os.remove(os.path.join(chats_dir(), chat_id + ".json"))


def show_chats():
    chats = list_chats()
    STATE["listing"] = [cid for cid, _ in chats]
    if not chats:
        print("no saved chats yet (chats save automatically after the first answer)")
        return
    for n, (cid, data) in enumerate(chats[:30], 1):
        when = data.get("updated", "")[:16].replace("T", " ")
        count = sum(1 for m in data.get("messages", []) if m["role"] == "user")
        mark = "*" if cid == STATE["chat_id"] else " "
        print(f"{mark}{n:3}. {when}  {count:3} msgs  {data.get('title', '')}")
    if len(chats) > 30:
        print(f"     ...and {len(chats) - 30} older")
    print("resume with /load N, delete with /delete N or /delete all")


# ---------- attachments ----------

TEXT_LIMIT_SHARE = 0.6  # a file may use at most this share of the context window
IMAGE_TYPES = (".png", ".jpg", ".jpeg", ".webp", ".gif")


def read_file(path):
    """Return (name, text, note) for a text or PDF file."""
    path = os.path.expanduser(path)
    name = os.path.basename(path)
    if path.lower().endswith(".pdf"):
        try:
            text = subprocess.run(["pdftotext", "-layout", path, "-"], capture_output=True,
                                  text=True, check=True).stdout
        except FileNotFoundError:
            raise RuntimeError("reading PDFs needs pdftotext: sudo apt install poppler-utils")
        except subprocess.CalledProcessError as e:
            raise RuntimeError(f"couldn't read {name}: {e.stderr.strip()}")
    else:
        with open(path, "rb") as f:
            raw = f.read()
        if b"\0" in raw[:4096]:
            raise RuntimeError(f"{name} looks like a binary file, not text")
        text = raw.decode("utf-8", errors="replace")
    return (name, *fit_text(text))


def fit_text(text):
    """Trim text so it fits the context window. Returns (text, note)."""
    limit = int(STATE["ctx"] * TEXT_LIMIT_SHARE * 4)  # roughly 4 characters per token
    tokens = len(text) // 4
    if len(text) <= limit:
        return text, f"~{tokens:,} tokens"
    return (text[:limit] + "\n[...rest cut off to fit...]",
            f"~{tokens:,} tokens, cut to ~{limit // 4:,}. Raise /ctx to fit more")


def attach_file(path):
    name, text, note = read_file(path)
    STATE["pending"].append({"kind": "file", "name": name, "text": text})
    return name, note


def attach_image(path):
    path = os.path.expanduser(path)
    if not path.lower().endswith(IMAGE_TYPES):
        raise RuntimeError("images must be png, jpg, webp or gif")
    with open(path, "rb") as f:
        data = base64.b64encode(f.read()).decode()
    STATE["pending"].append({"kind": "image", "name": os.path.basename(path), "data": data})
    warn = "" if "vision" in STATE["caps"] or not STATE["caps"] else \
        f" (warning: {STATE['model']} may not support images; try /model gemma4:12b)"
    return os.path.basename(path) + warn


def build_user_message(question):
    """Combine the question with any attached files and images."""
    parts, images = [], []
    for item in STATE["pending"]:
        if item["kind"] == "file":
            parts.append(f"Contents of the file {item['name']}:\n<<<\n{item['text']}\n>>>")
        else:
            images.append(item["data"])
    STATE["pending"] = []
    msg = {"role": "user", "content": "\n\n".join(parts + [question])}
    if images:
        msg["images"] = images
    return msg


# ---------- clipboard ----------

def copy_to_clipboard(text):
    """OSC 52: asks your terminal to put text on its clipboard. Works over SSH in most
    modern terminals (Windows Terminal, iTerm2 with clipboard access allowed, kitty...)."""
    sys.stdout.write("\033]52;c;" + base64.b64encode(text.encode()).decode() + "\a")
    sys.stdout.flush()


# ---------- calculator ----------

_OPS = {ast.Add: operator.add, ast.Sub: operator.sub, ast.Mult: operator.mul,
        ast.Div: operator.truediv, ast.FloorDiv: operator.floordiv, ast.Mod: operator.mod,
        ast.Pow: operator.pow, ast.USub: operator.neg, ast.UAdd: operator.pos}
_FUNCS = {n: getattr(math, n) for n in (
    "sqrt", "sin", "cos", "tan", "asin", "acos", "atan", "atan2", "sinh", "cosh", "tanh",
    "log", "log10", "log2", "exp", "floor", "ceil", "radians", "degrees", "hypot", "factorial")}
_FUNCS.update(abs=abs, round=round, min=min, max=max)
_CONSTS = {"pi": math.pi, "e": math.e, "tau": math.tau}


def _calc(node):
    """Evaluate a parsed expression, allowing only numbers, math operators and math functions."""
    if isinstance(node, ast.Constant) and type(node.value) in (int, float):
        return node.value
    if isinstance(node, ast.Name) and node.id in _CONSTS:
        return _CONSTS[node.id]
    if isinstance(node, ast.UnaryOp) and type(node.op) in _OPS:
        return _OPS[type(node.op)](_calc(node.operand))
    if isinstance(node, ast.BinOp) and type(node.op) in _OPS:
        left, right = _calc(node.left), _calc(node.right)
        if isinstance(node.op, ast.Pow) and left not in (0, 1, -1) and right > 0 \
                and math.log10(abs(left)) * right > 10_000:
            raise ValueError("result would be too large")
        return _OPS[type(node.op)](left, right)
    if isinstance(node, ast.Call) and isinstance(node.func, ast.Name) \
            and node.func.id in _FUNCS and not node.keywords:
        args = [_calc(a) for a in node.args]
        if node.func.id == "factorial" and args and args[0] > 2000:
            raise ValueError("factorial input too large")
        return _FUNCS[node.func.id](*args)
    raise ValueError("only numbers, + - * / ** % //, parentheses, pi, e and math functions are allowed")


def calculate(expression):
    expr = expression.replace("^", "**").replace("×", "*").replace("÷", "/")
    try:
        result = _calc(ast.parse(expr, mode="eval").body)
    except (SyntaxError, ValueError, TypeError, ZeroDivisionError, OverflowError) as e:
        return f"Could not calculate {expression}: {e}"
    if isinstance(result, float):
        result = f"{result:.12g}"
    return f"{expression} = {result}"


# ---------- web search and weather ----------

WEATHER_CODES = {0: "clear", 1: "mostly clear", 2: "partly cloudy", 3: "overcast",
                 45: "fog", 48: "fog", 51: "light drizzle", 53: "drizzle", 55: "heavy drizzle",
                 61: "light rain", 63: "rain", 65: "heavy rain", 71: "light snow", 73: "snow",
                 75: "heavy snow", 80: "rain showers", 81: "rain showers", 82: "heavy showers",
                 95: "thunderstorm"}


def web_search(query):
    try:
        results = DDGS().text(query, max_results=5)
    except Exception as e:
        return f"Search failed: {e}"
    if not results:
        return "No results."
    return "\n\n".join(f"{r.get('title', '')}\n{r.get('href', '')}\n{r.get('body', '')}"
                       for r in results)


def get_weather(city):
    """Live weather from Open-Meteo (free, no key)."""
    try:
        geo = requests.get("https://geocoding-api.open-meteo.com/v1/search",
                           params={"name": city, "count": 1}, timeout=15).json()
        if not geo.get("results"):
            return f"Could not find a city called {city}."
        place = geo["results"][0]
        w = requests.get("https://api.open-meteo.com/v1/forecast", params={
            "latitude": place["latitude"], "longitude": place["longitude"],
            "current": "temperature_2m,apparent_temperature,weather_code,wind_speed_10m,precipitation",
            "daily": "temperature_2m_max,temperature_2m_min,precipitation_probability_max,weather_code",
            "timezone": "auto", "forecast_days": 3}, timeout=15).json()
    except Exception as e:
        return f"Weather lookup failed: {e}"
    c, d = w["current"], w["daily"]
    lines = [f"{place['name']}, {place.get('admin1', '')}, {place.get('country', '')}",
             f"Now ({c['time']}): {c['temperature_2m']}C, feels like {c['apparent_temperature']}C, "
             f"{WEATHER_CODES.get(c['weather_code'], 'code ' + str(c['weather_code']))}, "
             f"wind {c['wind_speed_10m']} km/h, precipitation {c['precipitation']} mm"]
    for i, day in enumerate(d["time"]):
        lines.append(f"{day}: {d['temperature_2m_min'][i]} to {d['temperature_2m_max'][i]}C, "
                     f"{WEATHER_CODES.get(d['weather_code'][i], 'code ' + str(d['weather_code'][i]))}, "
                     f"{d['precipitation_probability_max'][i]}% chance of precipitation")
    return "\n".join(lines)


# ---------- tools the model can call ----------

def _tool(name, description, param, param_description):
    return {"type": "function", "function": {
        "name": name, "description": description,
        "parameters": {"type": "object", "required": [param],
                       "properties": {param: {"type": "string", "description": param_description}}}}}


TOOLS = [
    _tool("web_search", "Search the web for current or factual information. "
          "Returns titles, URLs and short snippets.", "query", "the search query"),
    _tool("get_weather", "Get the live current weather and 3-day forecast for a city.",
          "city", "city name, e.g. Vancouver"),
    _tool("calculate", "Evaluate a math expression exactly, e.g. 23*47, (3+4)**2/7 or "
          "sqrt(2)*pi. Use this for any arithmetic instead of working it out yourself.",
          "expression", "the expression to evaluate"),
]
TOOL_FUNCS = {"web_search": ("query", "searching", web_search),
              "get_weather": ("city", "weather", get_weather),
              "calculate": ("expression", "calculating", calculate)}


def run_tool(call):
    fn = call.get("function", {})
    name, args = fn.get("name"), fn.get("arguments") or {}
    if name not in TOOL_FUNCS:
        return f"Unknown tool {name}"
    param, label, func = TOOL_FUNCS[name]
    value = str(args.get(param, ""))
    print(f"\n[{label}: {value}]", flush=True)
    return func(value)


# ---------- talking to Ollama ----------

def installed_models():
    r = requests.get(f"{OLLAMA}/api/tags", timeout=10)
    r.raise_for_status()
    return r.json().get("models", [])


def model_caps(name):
    """What the model can do, e.g. ["completion", "tools", "vision", "thinking"].
    Empty list means Ollama didn't say."""
    try:
        r = requests.post(f"{OLLAMA}/api/show", json={"model": name}, timeout=10)
        return r.json().get("capabilities") or []
    except (requests.RequestException, ValueError):
        return []


def can(feature):
    return feature in STATE["caps"] or (not STATE["caps"] and feature == "tools")


def pull(name):
    print(f"downloading {name} ...")
    with requests.post(f"{OLLAMA}/api/pull", json={"model": name, "stream": True},
                       stream=True, timeout=None) as r:
        for line in r.iter_lines():
            if not line:
                continue
            msg = json.loads(line)
            if "error" in msg:
                print(f"\nerror: {msg['error']}")
                return False
            done, total = msg.get("completed"), msg.get("total")
            status = msg.get("status", "")
            if done and total:
                print(f"\r{status[:30]:30} {done / total:6.1%} of {total / 1e9:.1f} GB", end="", flush=True)
            else:
                print(f"\r{status[:60]:60}", end="", flush=True)
    print()
    return True


def use_model(name):
    names = [m["name"] for m in installed_models()]
    if name not in names and f"{name}:latest" not in names:
        if input(f"{name} isn't downloaded. Download it now? [y/N] ").strip().lower() != "y":
            return False
        if not pull(name):
            return False
    STATE["model"] = name
    STATE["caps"] = model_caps(name)
    save_config()
    extras = [f for f in ("tools", "vision", "thinking") if can(f)]
    print(f"now using {name}" + (f" (can use: {', '.join(extras)})" if extras else ""))
    if not can("tools"):
        print("  no tool calling: /s still works, but automatic search, weather and math are off")
    return True


def list_models():
    for m in installed_models():
        mark = "*" if m["name"] in (STATE["model"], STATE["model"] + ":latest") else " "
        print(f" {mark} {m['name']:55} {m.get('size', 0) / 1e9:5.1f} GB")
    print("switch with /model NAME (any Ollama or hf.co/... name; new ones get downloaded)")


def show_loaded():
    models = requests.get(f"{OLLAMA}/api/ps", timeout=10).json().get("models", [])
    if not models:
        print("nothing loaded right now (the model loads on your next message)")
    for m in models:
        size, vram = m.get("size", 0), m.get("size_vram", 0)
        gpu = vram / size * 100 if size else 0
        where = "100% GPU" if gpu >= 99.5 else f"{gpu:.0f}% GPU / {100 - gpu:.0f}% CPU (slower)"
        print(f"{m['name']}: {size / 1e9:.1f} GB loaded, {where}, "
              f"context {m.get('context_length', STATE['ctx'])}")


def format_stats(done):
    """One-line speed summary from Ollama's final message."""
    tokens, ns = done.get("eval_count"), done.get("eval_duration")
    if not tokens or not ns:
        return ""
    parts = [f"{tokens} tokens", f"{tokens / (ns / 1e9):.1f} tok/s"]
    load = done.get("load_duration", 0) / 1e9
    if load >= 1:
        parts.append(f"model load {load:.1f}s")
    return f"{DIM}[{' · '.join(parts)}]{RESET}"


# ---------- Esc to cancel ----------

class EscWatcher:
    """While the model is writing, watch the keyboard and call on_esc() if Esc is pressed."""

    def __init__(self, on_esc):
        self.on_esc = on_esc
        self.pressed = False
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
            self.pressed = True
            self.on_esc()
            return

    def __exit__(self, *exc):
        if self.active:
            self._stop.set()
            self.thread.join()
            termios.tcflush(self.fd, termios.TCIFLUSH)  # drop leftover keypresses
            termios.tcsetattr(self.fd, termios.TCSADRAIN, self.old)
        return False


# ---------- chatting ----------

def chat(messages):
    """Send the conversation to Ollama and stream the reply.
    Returns (text, tool_calls, cancelled, stats)."""
    body = {"model": STATE["model"], "messages": messages, "stream": True,
            "options": {"num_ctx": STATE["ctx"]}}
    if can("tools"):
        body["tools"] = TOOLS
    if can("thinking"):
        body["think"] = STATE["think"]
    text, calls, stats, thinking = "", [], {}, False
    with requests.post(f"{OLLAMA}/api/chat", json=body, stream=True, timeout=600) as r:
        if r.status_code != 200:
            raise RuntimeError(r.text)
        # Esc sends ourselves a Ctrl+C, which interrupts even a model that's still loading.
        # Leaving this block closes the connection, which tells Ollama to stop generating.
        with EscWatcher(on_esc=lambda: os.kill(os.getpid(), signal.SIGINT)) as esc:
            try:
                for line in r.iter_lines():
                    if esc.pressed:
                        break
                    if not line:
                        continue
                    data = json.loads(line)
                    msg = data.get("message", {})
                    if msg.get("thinking"):  # reasoning, shown dimmed and not kept
                        if not thinking:
                            print(f"{DIM}[thinking] ", end="")
                            thinking = True
                        print(msg["thinking"], end="", flush=True)
                    piece = msg.get("content", "")
                    if piece:
                        if thinking:
                            print(f"{RESET}\n")
                            thinking = False
                        print(piece, end="", flush=True)
                        text += piece
                    calls += msg.get("tool_calls") or []
                    if data.get("done"):
                        stats = data
            except KeyboardInterrupt:
                if not esc.pressed:
                    raise
            finally:
                if thinking:
                    print(RESET, end="")
    return text, calls, esc.pressed, stats


def answer(messages, question, force_search=False):
    if not STATE["title"]:
        STATE["title"] = " ".join(question.split())[:60]
    user_msg = build_user_message(question)
    if force_search and not can("tools"):
        # model can't use tools, so put the results straight into the question
        call = {"function": {"name": "web_search", "arguments": {"query": question}}}
        user_msg["content"] = f"Web search results:\n{run_tool(call)}\n\n{user_msg['content']}"
        messages.append(user_msg)
    else:
        messages.append(user_msg)
        if force_search:  # run the search ourselves, as if the model had asked for it
            call = {"function": {"name": "web_search", "arguments": {"query": question}}}
            messages.append({"role": "assistant", "content": "", "tool_calls": [call]})
            messages.append({"role": "tool", "tool_name": "web_search", "content": run_tool(call)})

    for _ in range(MAX_TOOL_ROUNDS + 1):
        try:
            text, calls, cancelled, stats = chat(messages)
        except KeyboardInterrupt:
            print("\n[stopped]")
            return
        except (RuntimeError, requests.RequestException) as e:
            print(f"\n[error from Ollama: {e}]")
            return
        if cancelled:
            if text:  # keep what it wrote so far, so follow-ups still make sense
                messages.append({"role": "assistant", "content": text})
                STATE["last_answer"] = text
            print("\n[stopped]")
            return
        reply = {"role": "assistant", "content": text}
        if calls:
            reply["tool_calls"] = calls
        messages.append(reply)
        if text:
            STATE["last_answer"] = text
        if not calls:
            print()
            if STATE["stats"] and format_stats(stats):
                print(format_stats(stats))
            return
        for call in calls:
            messages.append({"role": "tool",
                             "tool_name": call.get("function", {}).get("name", ""),
                             "content": run_tool(call)})


def system_prompt():
    parts = [f"Today is {datetime.date.today():%B %d, %Y}."]
    if can("tools"):
        parts.append("You have tools: web_search, get_weather for live weather, and calculate "
                     "for math. Use them for anything current, recent, or that you are not sure "
                     "about, and always use calculate for arithmetic. Otherwise answer directly "
                     "from your own knowledge. When you use search results, mention the source URLs.")
    parts.append("Reply in plain text only. Never use markdown: no asterisks, no pound-sign "
                 "headings, no bullet symbols, no tables, no backticks. Write in short normal paragraphs.")
    mem = memories()
    if mem:
        parts.append("Things the user asked you to remember:\n" + "\n".join(f"- {m}" for m in mem))
    if STATE["system"]:
        parts.append("Extra instructions from the user: " + STATE["system"])
    return "\n\n".join(parts)


def refresh_system(messages):
    messages[0] = {"role": "system", "content": system_prompt()}


def show_settings():
    print(f"model     {STATE['model']}  (can use: {', '.join(STATE['caps']) or 'unknown'})")
    print(f"context   {STATE['ctx']}")
    print(f"thinking  {'on' if STATE['think'] else 'off'}")
    print(f"stats     {'on' if STATE['stats'] else 'off'}")
    print(f"system    {STATE['system'] or '(none)'}")
    print(f"memories  {len(memories())}")
    print(f"settings  {config_file()}")
    print(f"chats     {chats_dir()}")
    print(f"memory    {memory_file()}")


def toggle(key, value, label):
    if value not in ("on", "off", ""):
        print(f"use /{key} on or /{key} off")
        return
    STATE[key] = (not STATE[key]) if value == "" else value == "on"
    save_config()
    print(f"{label} {'on' if STATE[key] else 'off'}")


def handle_command(cmd, rest, messages):
    """Run a slash command. Returns the (possibly new) message list, or None to quit."""
    if cmd == "/bye":
        return None
    elif cmd == "/help":
        print(__doc__)
    elif cmd in ("/new", "/clear"):
        messages = new_chat()
        print("started a new chat")
    elif cmd == "/s" and rest:
        answer(messages, rest, force_search=True)
        save_chat(messages)
    elif cmd == "/file" and rest:
        name, note = attach_file(rest)
        print(f"attached {name} ({note}). Now ask your question.")
    elif cmd == "/img" and rest:
        print(f"attached {attach_image(rest)}. Now ask your question.")
    elif cmd == "/think":
        if not can("thinking"):
            print(f"{STATE['model']} doesn't support thinking. Models like Qwen3.8 do.")
        else:
            toggle("think", rest, "thinking")
    elif cmd == "/stats":
        toggle("stats", rest, "speed stats")
    elif cmd == "/copy":
        if STATE["last_answer"]:
            copy_to_clipboard(STATE["last_answer"])
            print("copied the last answer (if nothing pasted, your terminal may block clipboard access)")
        else:
            print("nothing to copy yet")
    elif cmd == "/system":
        if rest == "reset":
            STATE["system"] = ""
            print("custom instructions removed")
        elif rest:
            STATE["system"] = rest
            print("custom instructions saved, they apply to every chat until /system reset")
        else:
            print(f"custom instructions: {STATE['system'] or '(none)'}")
            print("set with /system TEXT, remove with /system reset")
            return messages
        save_config()
        refresh_system(messages)
    elif cmd == "/remember" and rest:
        print(f"remembered (memory {remember(rest)}). It applies to every chat.")
        refresh_system(messages)
    elif cmd == "/memory":
        items = memories()
        for n, m in enumerate(items, 1):
            print(f"{n:3}. {m}")
        print("no memories yet, add one with /remember TEXT" if not items else
              "delete with /forget N or /forget all")
    elif cmd == "/forget" and rest:
        if rest == "all" and input("delete every memory? [y/N] ").strip().lower() != "y":
            return messages
        removed = forget(rest)
        print(f"forgot {len(removed)} memor{'y' if len(removed) == 1 else 'ies'}")
        refresh_system(messages)
    elif cmd == "/chats":
        show_chats()
    elif cmd == "/load" and rest:
        messages, data = load_chat(pick_chat(rest))
        print(f"resumed: {data.get('title', '')}")
        if STATE["last_answer"]:
            print(f"{DIM}last answer: {STATE['last_answer'][:300]}{RESET}")
    elif cmd == "/delete" and rest:
        if rest == "all":
            chats = list_chats()
            if input(f"delete all {len(chats)} saved chats? [y/N] ").strip().lower() == "y":
                for cid, _ in chats:
                    delete_chat(cid)
                STATE["listing"], STATE["chat_id"] = [], None
                print(f"deleted {len(chats)} chats")
        else:
            cid = pick_chat(rest)
            delete_chat(cid)
            STATE["listing"].remove(cid)
            if cid == STATE["chat_id"]:
                STATE["chat_id"] = None  # keep talking; it will save as a new chat
            print("deleted. Numbers have shifted, so check /chats before deleting more.")
    elif cmd == "/model" and rest:
        if use_model(rest):
            refresh_system(messages)
    elif cmd == "/model":
        list_models()
    elif cmd == "/ctx" and rest.isdigit():
        STATE["ctx"] = int(rest)
        save_config()
        print(f"context length set to {STATE['ctx']} (applies from your next message)")
    elif cmd == "/ctx":
        print(f"context length is {STATE['ctx']}. Set it with /ctx 16384")
    elif cmd == "/ps":
        show_loaded()
    elif cmd == "/settings":
        show_settings()
    else:
        print("unknown command or missing argument, try /help")
    return messages


def parse_args(argv):
    p = argparse.ArgumentParser(prog="ask", add_help=True,
                                description="Terminal agent harness for local LLMs.")
    p.add_argument("question", nargs="*")
    p.add_argument("-s", "--search", action="store_true", help="always search the web first")
    p.add_argument("-m", "--model", help="use this model for this run only")
    p.add_argument("-f", "--file", action="append", default=[], help="attach a text or PDF file")
    p.add_argument("-i", "--image", action="append", default=[], help="attach an image")
    p.add_argument("-c", "--continue", dest="resume", action="store_true",
                   help="continue your most recent chat")
    p.add_argument("--think", action="store_true", help="let the model reason first (this run)")
    return p.parse_args(argv)


def main(argv=None):
    load_config()
    args = parse_args(sys.argv[1:] if argv is None else argv)
    if args.model:
        STATE["model"] = args.model  # this run only, not saved
    if args.think:
        STATE["think"] = True
    STATE["caps"] = model_caps(STATE["model"])
    messages = new_chat()

    try:
        for path in args.file:
            print(f"{DIM}attached {' ('.join(attach_file(path))}){RESET}")
        for path in args.image:
            print(f"{DIM}attached {attach_image(path)}{RESET}")
        if args.question and not sys.stdin.isatty():  # e.g. cat log.txt | ask "what's wrong?"
            piped = sys.stdin.read()
            if piped.strip():
                STATE["pending"].append({"kind": "file", "name": "piped input",
                                         "text": fit_text(piped)[0]})
    except (OSError, RuntimeError) as e:
        sys.exit(f"ask: {e}")

    if args.question:
        answer(messages, " ".join(args.question), force_search=args.search)
        return

    if args.resume:
        chats = list_chats()
        if chats:
            messages, data = load_chat(chats[0][0])
            print(f"resumed: {data.get('title', '')}")
        else:
            print("no saved chats yet, starting a new one")

    print(f"chatting with {STATE['model']} (context {STATE['ctx']}). /help for commands.")
    while True:
        try:
            q = input("\n>>> ").strip()
        except (EOFError, KeyboardInterrupt):
            print()
            break
        if not q:
            continue
        if not q.startswith("/"):
            answer(messages, q)
            save_chat(messages)
            continue
        cmd, _, rest = q.partition(" ")
        try:
            messages = handle_command(cmd, rest.strip(), messages)
        except requests.RequestException as e:
            print(f"[can't reach Ollama: {e}]")
        except (OSError, RuntimeError, ValueError, IndexError) as e:
            print(f"[{e}]")
        if messages is None:
            break


if __name__ == "__main__":
    main()
