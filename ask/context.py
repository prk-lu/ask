"""Keeping conversations inside the model's context window.

A model can only read `ctx` tokens at once. When a chat grows past that, Ollama silently
drops the oldest text, which can include the system prompt. So before each request we
estimate the size, and if it's too big we summarize the oldest turns into a short note.
"""
import json

CHARS_PER_TOKEN = 4    # rough, but close enough for English text and code
IMAGE_TOKENS = 300     # rough cost of one attached image
KEEP_TURNS = 2         # the most recent exchanges are never summarized
SUMMARY_TAG = "[Summary of our earlier conversation]"
SUMMARY_PROMPT = (
    "You compress conversations. Summarize the conversation you are given in under 250 words. "
    "Keep facts, names, numbers, code identifiers, decisions, what the user wants, and any "
    "open questions. Write plain sentences, no markdown, no preamble.")


def estimate(messages, tools=None):
    """Rough token count for a list of chat messages (plus tool definitions)."""
    total = 0
    for m in messages:
        total += 4 + len(m.get("content") or "") // CHARS_PER_TOKEN
        total += IMAGE_TOKENS * len(m.get("images") or [])
        if m.get("tool_calls"):
            total += len(json.dumps(m["tool_calls"])) // CHARS_PER_TOKEN
    if tools:
        total += len(json.dumps(tools)) // CHARS_PER_TOKEN
    return total


def reply_reserve(ctx):
    """Room kept free for the model's answer."""
    return min(1024, ctx // 4)


def budget(ctx):
    return ctx - reply_reserve(ctx)


def turn_starts(messages):
    """Indexes where each exchange begins. Cutting only here keeps every tool call
    together with its result."""
    return [i for i, m in enumerate(messages) if m["role"] == "user"]


def split(messages, keep_turns=KEEP_TURNS):
    """Split (non-system) messages into (old, recent) at an exchange boundary."""
    starts = turn_starts(messages)
    if len(starts) <= keep_turns:
        return [], messages
    cut = starts[-keep_turns]
    return messages[:cut], messages[cut:]


def transcript(messages, max_chars, per_message=1500):
    """Turn messages into plain text for the summarizer."""
    lines = []
    for m in messages:
        content = (m.get("content") or "")[:per_message]
        if m["role"] == "tool":
            lines.append(f"Tool result ({m.get('tool_name', '')}): {content}")
        elif m["role"] == "assistant":
            calls = ", ".join(f"{c['function']['name']}({json.dumps(c['function'].get('arguments', {}))})"
                              for c in m.get("tool_calls") or [])
            lines.append(f"Assistant: {content}" + (f" [used tools: {calls}]" if calls else ""))
        else:
            lines.append(f"User: {content}")
    text = "\n\n".join(lines)
    if len(text) > max_chars:  # keep the start and the end, which matter most
        half = max_chars // 2
        text = text[:half] + "\n\n[...]\n\n" + text[-half:]
    return text
