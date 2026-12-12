"""Talking to model servers. This is the only file that knows their APIs.

Ollama        Ollama's own API
OpenAICompat  the OpenAI-style API most other servers speak (Strata, llama.cpp, vLLM, LM Studio)
Engine        one OpenAI-style server that ask can start and stop itself
Router        what the rest of ask talks to: sends each model to the right server, and swaps
              servers on the GPU when you switch between them

Models on an engine are named MODEL@ENGINE, e.g. qwen4-35b-a3b-compact@strata.
"""
import json, os, re, shlex, subprocess, time
import requests

from . import storage


class BackendError(Exception):
    pass


class Ollama:
    def __init__(self, url="http://127.0.0.1:11434"):
        self.url = url.rstrip("/")

    def models(self):
        r = requests.get(f"{self.url}/api/tags", timeout=10)
        r.raise_for_status()
        return r.json().get("models", [])

    def has_model(self, name):
        names = [m["name"] for m in self.models()]
        return name in names or f"{name}:latest" in names

    def caps(self, model):
        """What a model can do, e.g. ["completion", "tools", "vision", "thinking"].
        An empty list means Ollama didn't say."""
        try:
            r = requests.post(f"{self.url}/api/show", json={"model": model}, timeout=10)
            return r.json().get("capabilities") or []
        except (requests.RequestException, ValueError):
            return []

    def loaded(self):
        return requests.get(f"{self.url}/api/ps", timeout=10).json().get("models", [])

    def unload(self, model):
        """Free the GPU memory a model is using."""
        with requests.post(f"{self.url}/api/generate", json={"model": model, "keep_alive": 0}, timeout=30):
            pass

    def pull(self, model):
        """Download a model, yielding progress dicts."""
        with requests.post(f"{self.url}/api/pull", json={"model": model, "stream": True},
                           stream=True, timeout=None) as r:
            for line in r.iter_lines():
                if line:
                    msg = json.loads(line)
                    if "error" in msg:
                        raise BackendError(msg["error"])
                    yield msg

    def chat(self, model, messages, ctx, tools=None, think=None):
        """Stream a reply. Yields events:
          {"type": "thinking", "text": ...}   reasoning (only if think is on)
          {"type": "token", "text": ...}      a piece of the answer
          {"type": "tool_calls", "calls": [...]}
          {"type": "done", "stats": {...}}
        """
        body = {"model": model, "messages": messages, "stream": True, "options": {"num_ctx": ctx}}
        if tools:
            body["tools"] = tools
        if think is not None:
            body["think"] = think
        try:
            with requests.post(f"{self.url}/api/chat", json=body, stream=True, timeout=600) as r:
                if r.status_code != 200:
                    raise BackendError(r.text.strip())
                for line in r.iter_lines():
                    if not line:
                        continue
                    data = json.loads(line)
                    msg = data.get("message", {})
                    if msg.get("thinking"):
                        yield {"type": "thinking", "text": msg["thinking"]}
                    if msg.get("content"):
                        yield {"type": "token", "text": msg["content"]}
                    if msg.get("tool_calls"):
                        yield {"type": "tool_calls", "calls": msg["tool_calls"]}
                    if data.get("done"):
                        yield {"type": "done", "stats": data}
        except requests.RequestException as e:
            raise BackendError(f"can't reach Ollama: {e}") from e

    def complete(self, model, messages, ctx):
        """Non-interactive call that just returns the text (used for summaries)."""
        return "".join(e["text"] for e in self.chat(model, messages, ctx) if e["type"] == "token")


# ---------- OpenAI-style servers ----------

def _mime(b64):
    for start, mime in (("/9j/", "image/jpeg"), ("iVBOR", "image/png"), ("R0lG", "image/gif"),
                        ("UklGR", "image/webp")):
        if b64.startswith(start):
            return mime
    return "image/png"


def to_openai(messages):
    """Ollama-style messages (what ask keeps) -> OpenAI-style messages."""
    out, waiting = [], []  # waiting: ids of tool calls not answered yet, in order
    for m in messages:
        role, content = m["role"], m.get("content") or ""
        if role == "assistant":
            msg = {"role": "assistant", "content": content}
            if m.get("tool_calls"):
                msg["tool_calls"] = []
                for i, call in enumerate(m["tool_calls"]):
                    fn = call.get("function", {})
                    args = fn.get("arguments", {})
                    msg["tool_calls"].append({
                        "id": call.get("id") or f"call_{len(out)}_{i}", "type": "function",
                        "function": {"name": fn.get("name", ""),
                                     "arguments": args if isinstance(args, str) else json.dumps(args)}})
                waiting = [c["id"] for c in msg["tool_calls"]]
            out.append(msg)
        elif role == "tool":
            call_id = waiting.pop(0) if waiting else f"call_{len(out)}"
            out.append({"role": "tool", "tool_call_id": call_id, "content": content})
        elif role == "user" and m.get("images"):
            parts = [{"type": "text", "text": content}]
            parts += [{"type": "image_url", "image_url": {"url": f"data:{_mime(b)};base64,{b}"}}
                      for b in m["images"]]
            out.append({"role": "user", "content": parts})
        else:
            out.append({"role": role, "content": content})
    return out


EFFORT_NAMES = {"off": "none", "extra": "xhigh"}  # ask's levels -> reasoning_effort values


class OpenAICompat:
    def __init__(self, url, name="server", api_key=None, config=None):
        self.url, self.name, self.api_key = url.rstrip("/"), name, api_key
        self.config = config if config is not None else {}  # remembers if effort isn't accepted

    def _headers(self):
        return {"Authorization": f"Bearer {self.api_key}"} if self.api_key else {}

    def models(self):
        """[{"id": ..., "caps": [...], "ctx": int or None}, ...] for the models it serves."""
        with requests.get(f"{self.url}/v1/models", headers=self._headers(), timeout=5) as r:
            r.raise_for_status()
            data = r.json().get("data", [])
        out = []
        for m in data:
            if (m.get("status") or {}).get("value", "loaded") != "loaded":
                continue  # still starting up
            inputs = (m.get("architecture") or {}).get("input_modalities") or ["text"]
            caps = ["completion", "tools"] + (["vision"] if "image" in inputs else [])
            ctx = m.get("max_model_len") or m.get("context_length") or (m.get("meta") or {}).get("n_ctx")
            out.append({"id": m["id"], "caps": caps, "ctx": ctx})
        return out

    def up(self):
        try:
            return bool(self.models())
        except (requests.RequestException, ValueError):
            return False

    def chat(self, model, messages, ctx=None, tools=None, think=None, effort=None):
        """Same events as Ollama.chat, plus {"type": "notice"}. The server sets its own context
        length, so ctx is unused. effort (low, medium...) is sent as reasoning_effort."""
        body = {"model": model, "messages": to_openai(messages), "stream": True,
                "stream_options": {"include_usage": True}}
        if tools:
            body["tools"] = tools
        if effort and effort not in ("auto", "on") and not self.config.get("no_effort"):
            body["reasoning_effort"] = EFFORT_NAMES.get(effort, effort)
        usage, calls, pieces = {}, {}, 0
        started = first = None
        try:
            r = requests.post(f"{self.url}/v1/chat/completions", json=body, headers=self._headers(),
                              stream=True, timeout=600)
            if r.status_code in (400, 422) and "reasoning_effort" in body and \
                    re.search(r"reasoning|effort", r.text, re.I):
                r.close()  # this server doesn't take it: remember, and ask again without
                self.config["no_effort"] = True
                del body["reasoning_effort"]
                yield {"type": "notice", "text": f"{self.name} doesn't accept an effort level per message, "
                                                 "so it uses its own setting (see its start command)"}
                r = requests.post(f"{self.url}/v1/chat/completions", json=body, headers=self._headers(),
                                  stream=True, timeout=600)
            with r:
                if r.status_code != 200:
                    raise BackendError(f"{self.name} said: {r.text.strip()[:300]}")
                started = time.time()
                for raw in r.iter_lines():
                    # always UTF-8: without a charset, requests would guess Latin-1 and turn ° into Â°
                    line = raw.decode("utf-8", errors="replace")
                    if not line or not line.startswith("data:"):
                        continue
                    data = line[5:].strip()
                    if data == "[DONE]":
                        break
                    chunk = json.loads(data)
                    if chunk.get("error"):
                        raise BackendError(f"{self.name} said: {chunk['error']}")
                    usage = chunk.get("usage") or usage
                    for choice in chunk.get("choices") or []:
                        delta = choice.get("delta") or {}
                        reasoning = delta.get("reasoning_content") or delta.get("reasoning")
                        for kind, text in (("thinking", reasoning), ("token", delta.get("content"))):
                            if text:
                                first = first or time.time()
                                pieces += 1
                                yield {"type": kind, "text": text}
                        for tc in delta.get("tool_calls") or []:
                            slot = calls.setdefault(tc.get("index", len(calls)), {"id": "", "name": "", "args": ""})
                            fn = tc.get("function") or {}
                            slot["id"] = tc.get("id") or slot["id"]
                            slot["name"] = slot["name"] or fn.get("name") or ""
                            slot["args"] += fn.get("arguments") or ""
        except requests.RequestException as e:
            raise BackendError(f"can't reach {self.name} at {self.url}: {e}") from e
        except ValueError as e:
            raise BackendError(f"{self.name} sent something ask couldn't read: {e}") from e
        if calls:
            found = []
            for _, slot in sorted(calls.items()):
                try:
                    args = json.loads(slot["args"] or "{}")
                except ValueError:
                    args = {}
                found.append({"id": slot["id"], "function": {"name": slot["name"], "arguments": args}})
            yield {"type": "tool_calls", "calls": found}
        end = time.time()
        tokens = usage.get("completion_tokens") or pieces
        yield {"type": "done", "stats": {
            "eval_count": tokens, "prompt_eval_count": usage.get("prompt_tokens"),
            "eval_duration": int((end - (first or started or end)) * 1e9)}}

    def complete(self, model, messages, ctx=None):
        return "".join(e["text"] for e in self.chat(model, messages) if e["type"] == "token")


class Engine:
    """An OpenAI-style server, optionally with commands ask uses to start and stop it.
    Its settings live in settings["engines"][name]: url, start, stop, api_key, and the
    models it was last seen serving (so they can be listed while it's off)."""

    START_WAIT = 600   # seconds; a big model can take a while to load
    STOP_WAIT = 60
    processes = {}     # start commands that are still running, by engine name

    def __init__(self, name, config):
        self.name, self.config = name, config
        self.client = OpenAICompat(config["url"], name, config.get("api_key"), config)

    def models(self):
        """Models it serves now, or the ones it served last time if it's off."""
        try:
            found = self.client.models()
        except (requests.RequestException, ValueError):
            return self.config.get("models", {}), False
        if found:
            self.config["models"] = {m["id"]: {"caps": m["caps"], "ctx": m["ctx"]} for m in found}
        return self.config.get("models", {}), bool(found)

    def running(self):
        return self.client.up()

    def start(self):
        cmd = self.config.get("start")
        if not cmd:
            raise BackendError(f"{self.name} isn't running at {self.config['url']}. Start it yourself, "
                               f"or tell ask how with /engine add {self.name} {self.config['url']} --start \"COMMAND\"")
        old = Engine.processes.pop(self.name, None)
        if old:
            old.poll()  # collect it if it has finished
        log = os.path.join(storage.cache_dir(), f"engine-{self.name}.log")
        os.makedirs(os.path.dirname(log), exist_ok=True)
        try:
            with open(log, "ab") as out:  # it may keep running in the foreground, so don't wait for it
                Engine.processes[self.name] = subprocess.Popen(
                    shlex.split(cmd), stdout=out, stderr=out, stdin=subprocess.DEVNULL, start_new_session=True)
        except (OSError, ValueError) as e:
            raise BackendError(f"couldn't run {self.name}'s start command: {e}") from e
        deadline = time.time() + self.START_WAIT
        while time.time() < deadline:
            proc = Engine.processes[self.name]
            if self.running():
                self.models()  # remember what it serves
                proc.poll()
                return
            if proc.poll() not in (None, 0):  # the start command failed
                raise BackendError(f"{self.name}'s start command failed (exit {proc.returncode}). See {log}")
            time.sleep(2)
        raise BackendError(f"{self.name} didn't come up within {self.START_WAIT // 60} minutes. See {log}")

    def stop(self):
        cmd = self.config.get("stop")
        if not cmd:
            return False
        try:
            done = subprocess.run(shlex.split(cmd), capture_output=True, text=True,
                                  timeout=self.STOP_WAIT, stdin=subprocess.DEVNULL)
        except (OSError, ValueError, subprocess.TimeoutExpired) as e:
            raise BackendError(f"couldn't stop {self.name}: {e}") from e
        deadline = time.time() + self.STOP_WAIT
        while time.time() < deadline and self.running():
            time.sleep(1)
        if self.running():
            why = (done.stderr or done.stdout).strip()[-300:]
            raise BackendError(f"{self.name} is still running after its stop command" + (f": {why}" if why else ""))
        return True


class Router:
    """Looks like one backend to the rest of ask, but holds Ollama plus any engines."""

    def __init__(self, ollama_url, engines=None):
        self.ollama = Ollama(ollama_url)
        self.engine_configs = engines if engines is not None else {}

    def engines(self):
        return [Engine(name, cfg) for name, cfg in self.engine_configs.items()]

    def split(self, model):
        """(Engine, model id) for MODEL@ENGINE, or (None, model) for an Ollama model."""
        if "@" in model:
            mid, _, name = model.rpartition("@")
            if name in self.engine_configs:
                return Engine(name, self.engine_configs[name]), mid
        return None, model

    def resolve(self, name):
        """Let a bare engine name stand for its model when it serves just one."""
        if name in self.engine_configs:
            known, _ = Engine(name, self.engine_configs[name]).models()
            if len(known) == 1:
                return f"{next(iter(known))}@{name}"
            raise BackendError(f"{name} serves {len(known)} models. Pick one from /model")
        return name

    def models(self):
        out, error = [], None
        try:
            out = [dict(m) for m in self.ollama.models()]
        except requests.RequestException as e:
            error = e
        for engine in self.engines():
            known, live = engine.models()
            for mid in known:
                out.append({"name": f"{mid}@{engine.name}", "engine": engine.name, "running": live})
        if not out and error:
            raise BackendError(f"can't reach Ollama: {error}")
        return out

    def has_model(self, name):
        engine, mid = self.split(name)
        if engine:
            return mid in engine.models()[0]
        return self.ollama.has_model(name)

    def caps(self, model):
        engine, mid = self.split(model)
        if engine:
            known, _ = engine.models()  # refreshes what it serves and its context length, if it's up
            return (known.get(mid) or {}).get("caps") or ["completion", "tools"]
        return self.ollama.caps(model)

    def context_limit(self, model):
        engine, mid = self.split(model)
        if engine:
            return (engine.config.get("models", {}).get(mid) or {}).get("ctx")
        return None

    def loaded(self):
        try:
            out = list(self.ollama.loaded())
        except requests.RequestException:
            out = []
        for engine in self.engines():
            known, live = engine.models()
            if live:
                out += [{"name": f"{mid}@{engine.name}", "engine": engine.name, "context_length": info.get("ctx")}
                        for mid, info in known.items()]
        return out

    def pull(self, model):
        engine, _ = self.split(model)
        if engine:
            raise BackendError(f"ask can't download models for {engine.name}. Install them with its own tools")
        return self.ollama.pull(model)

    def prepare(self, model):
        """Make room on the GPU for `model`, starting or stopping engines as needed.
        Yields a short note for each thing it does."""
        engine, _ = self.split(model)
        if engine:
            if engine.running():
                return
            if engine.config.get("start"):
                try:
                    for m in self.ollama.loaded():
                        self.ollama.unload(m["name"])
                        yield f"unloaded {m['name']} to free the GPU"
                except requests.RequestException:
                    pass  # Ollama isn't running, so it isn't using the GPU either
                yield f"starting {engine.name} (this can take a minute)"
            engine.start()
            yield f"{engine.name} is ready"
        else:
            for other in self.engines():
                if other.config.get("stop") and other.running():
                    yield f"stopping {other.name} to free the GPU"
                    other.stop()

    takes_effort = True

    def chat(self, model, messages, ctx, tools=None, think=None, effort=None):
        engine, mid = self.split(model)
        if engine:
            return engine.client.chat(mid, messages, ctx, tools, effort=effort)
        return self.ollama.chat(model, messages, ctx, tools, think)

    def complete(self, model, messages, ctx):
        engine, mid = self.split(model)
        if engine:
            return engine.client.complete(mid, messages)
        return self.ollama.complete(model, messages, ctx)
