"""Talking to Ollama. This is the only file that knows Ollama's API, so supporting
another backend (llama.cpp, vLLM, a cloud API) means writing one more class like this."""
import json
import requests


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
