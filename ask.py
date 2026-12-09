#!/usr/bin/env python3
"""ask: chat with a local Ollama model that can search the web and check the weather.

  ask                          start a chat
  ask "question"               ask one question and exit
  ask -s "question"            always search the web first
  ask -m MODEL ...             use a specific model this time

Press Esc (or Ctrl+C) while the model is writing to stop it.

In chat:  /s question   force a web search      /model        list models
          /model NAME   switch (pulls if new)   /ctx N        set context length
          /ps           what's loaded, GPU %    /clear        reset conversation
          /help         show this               /bye          quit
"""
import datetime, json, os, readline, select, signal, sys, termios, threading, tty
import requests
from ddgs import DDGS

OLLAMA = "http://127.0.0.1:11434"
CONFIG = os.path.expanduser("~/.config/ask/config.json")
MAX_TOOL_ROUNDS = 5  # per question, so it can't loop forever

STATE = {"model": "gemma-plain", "ctx": 8192, "tools": True}

TOOLS = [{
    "type": "function",
    "function": {
        "name": "web_search",
        "description": "Search the web for current or factual information. "
                       "Returns titles, URLs and short snippets.",
        "parameters": {
            "type": "object",
            "properties": {"query": {"type": "string", "description": "the search query"}},
            "required": ["query"],
        },
    },
}, {
    "type": "function",
    "function": {
        "name": "get_weather",
        "description": "Get the live current weather and 3-day forecast for a city.",
        "parameters": {
            "type": "object",
            "properties": {"city": {"type": "string", "description": "city name, e.g. Vancouver"}},
            "required": ["city"],
        },
    },
}]

WEATHER_CODES = {0: "clear", 1: "mostly clear", 2: "partly cloudy", 3: "overcast",
                 45: "fog", 48: "fog", 51: "light drizzle", 53: "drizzle", 55: "heavy drizzle",
                 61: "light rain", 63: "rain", 65: "heavy rain", 71: "light snow", 73: "snow",
                 75: "heavy snow", 80: "rain showers", 81: "rain showers", 82: "heavy showers",
                 95: "thunderstorm"}


# ---------- settings ----------

def load_config():
    try:
        with open(CONFIG) as f:
            STATE.update({k: v for k, v in json.load(f).items() if k in ("model", "ctx")})
    except (OSError, ValueError):
        pass
    if os.getenv("ASK_MODEL"):
        STATE["model"] = os.environ["ASK_MODEL"]


def save_config():
    os.makedirs(os.path.dirname(CONFIG), exist_ok=True)
    with open(CONFIG, "w") as f:
        json.dump({"model": STATE["model"], "ctx": STATE["ctx"]}, f)


# ---------- Ollama model management ----------

def installed_models():
    r = requests.get(f"{OLLAMA}/api/tags", timeout=10)
    r.raise_for_status()
    return r.json().get("models", [])


def supports_tools(name):
    """Ask Ollama whether the model can call tools. Assume yes if Ollama doesn't say."""
    try:
        r = requests.post(f"{OLLAMA}/api/show", json={"model": name}, timeout=10)
        caps = r.json().get("capabilities")
        return True if caps is None else "tools" in caps
    except (requests.RequestException, ValueError):
        return True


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
            return
        if not pull(name):
            return
    STATE["model"] = name
    STATE["tools"] = supports_tools(name)
    save_config()
    print(f"now using {name}" + ("" if STATE["tools"] else
          " (no tool calling: /s still works, automatic search and weather are off)"))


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
        print(f"{m['name']}: {size / 1e9:.1f} GB loaded, {where}, context {m.get('context_length', STATE['ctx'])}")


# ---------- tools ----------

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


def run_tool(call):
    fn = call.get("function", {})
    name, args = fn.get("name"), fn.get("arguments") or {}
    if name == "web_search":
        print(f"\n[searching: {args.get('query', '')}]", flush=True)
        return web_search(args.get("query", ""))
    if name == "get_weather":
        print(f"\n[weather: {args.get('city', '')}]", flush=True)
        return get_weather(args.get("city", ""))
    return f"Unknown tool {name}"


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
    Returns (text, tool_calls, cancelled)."""
    body = {"model": STATE["model"], "messages": messages, "stream": True,
            "think": False, "options": {"num_ctx": STATE["ctx"]}}
    if STATE["tools"]:
        body["tools"] = TOOLS
    text, calls = "", []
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
                    msg = json.loads(line).get("message", {})
                    piece = msg.get("content", "")
                    if piece:
                        print(piece, end="", flush=True)
                        text += piece
                    calls += msg.get("tool_calls") or []
            except KeyboardInterrupt:
                if not esc.pressed:
                    raise
    return text, calls, esc.pressed


def answer(messages, question, force_search=False):
    if force_search and not STATE["tools"]:
        # model can't use tools, so put the results straight into the question
        call = {"function": {"name": "web_search", "arguments": {"query": question}}}
        messages.append({"role": "user", "content":
                         f"Web search results:\n{run_tool(call)}\n\nQuestion: {question}"})
    else:
        messages.append({"role": "user", "content": question})
        if force_search:  # run the search ourselves, as if the model had asked for it
            call = {"function": {"name": "web_search", "arguments": {"query": question}}}
            messages.append({"role": "assistant", "content": "", "tool_calls": [call]})
            messages.append({"role": "tool", "tool_name": "web_search", "content": run_tool(call)})

    for _ in range(MAX_TOOL_ROUNDS + 1):
        try:
            text, calls, cancelled = chat(messages)
        except KeyboardInterrupt:
            print("\n[stopped]")
            return
        except (RuntimeError, requests.RequestException) as e:
            print(f"\n[error from Ollama: {e}]")
            return
        if cancelled:
            if text:  # keep what it wrote so far, so follow-ups still make sense
                messages.append({"role": "assistant", "content": text})
            print("\n[stopped]")
            return
        reply = {"role": "assistant", "content": text}
        if calls:
            reply["tool_calls"] = calls
        messages.append(reply)
        if not calls:
            print()
            return
        for call in calls:
            messages.append({"role": "tool",
                             "tool_name": call.get("function", {}).get("name", ""),
                             "content": run_tool(call)})


def system_prompt():
    tools = ("You have a web_search tool and a get_weather tool for live weather. Use them for "
             "anything current, recent, or that you are not sure about; otherwise answer directly "
             "from your own knowledge. When you use search results, mention the source URLs. "
             if STATE["tools"] else "")
    return (f"Today is {datetime.date.today():%B %d, %Y}. {tools}Reply in plain text only. "
            "Never use markdown: no asterisks, no pound-sign headings, no bullet symbols, "
            "no tables, no backticks. Write in short normal paragraphs.")


def main():
    load_config()
    args = sys.argv[1:]
    force = False
    while args and args[0] in ("-s", "--search", "-m", "--model"):
        if args[0] in ("-s", "--search"):
            force, args = True, args[1:]
        elif len(args) > 1:
            STATE["model"], args = args[1], args[2:]  # this run only, not saved
        else:
            sys.exit("usage: ask -m MODEL ...")
    STATE["tools"] = supports_tools(STATE["model"])
    messages = [{"role": "system", "content": system_prompt()}]

    if args:
        answer(messages, " ".join(args), force_search=force)
        return

    print(f"chatting with {STATE['model']} (context {STATE['ctx']}). /help for commands.")
    while True:
        try:
            q = input("\n>>> ").strip()
        except (EOFError, KeyboardInterrupt):
            print()
            break
        if not q:
            continue
        cmd, _, rest = q.partition(" ")
        rest = rest.strip()
        try:
            if cmd == "/bye":
                break
            elif cmd == "/help":
                print(__doc__)
            elif cmd == "/clear":
                messages = [{"role": "system", "content": system_prompt()}]
                print("conversation cleared.")
            elif cmd == "/s" and rest:
                answer(messages, rest, force_search=True)
            elif cmd == "/model" and rest:
                use_model(rest)
                messages[0] = {"role": "system", "content": system_prompt()}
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
            elif cmd.startswith("/"):
                print("unknown command, try /help")
            else:
                answer(messages, q)
        except requests.RequestException as e:
            print(f"[can't reach Ollama: {e}]")


if __name__ == "__main__":
    main()
