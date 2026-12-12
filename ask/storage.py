"""Where settings, memories and chats are kept on disk.

settings  ~/.config/ask/config.json
memories  ~/.local/share/ask/memory.json
chats     ~/.local/share/ask/chats/<id>.json
text read from your documents, so each file is only read once: ~/.cache/ask/docs/
"""
import copy, datetime, json, os

DEFAULT_SETTINGS = {
    "model": "gemma-plain",   # model used for chats
    "vision_model": "",       # used for messages with images when the main model can't read images
    "ctx": 8192,              # context length in tokens
    "effort": "auto",         # how hard reasoning models think: auto, off, low, medium, high, extra
    "stats": True,            # show speed after each reply
    "system": "",             # extra instructions added to every chat
    "library": "",            # folder holding your folders of documents (see /library)
    "folder": "",             # the one the model can search right now (see /use)
    "engines": {},            # other model servers, e.g. Strata (see /engine)
    "format": "rich",         # rich: render markdown and math; plain: simple text (see /format)
    "pdf_style": "minimal",   # minimal (like a new Word document) or classic (see /pdf)
    "outputs": "",            # where made files go; empty means an outputs folder in your library (see /files)
}


def config_file():
    base = os.getenv("XDG_CONFIG_HOME") or os.path.expanduser("~/.config")
    return os.path.join(base, "ask", "config.json")


def data_dir():
    base = os.getenv("XDG_DATA_HOME") or os.path.expanduser("~/.local/share")
    return os.path.join(base, "ask")


def cache_dir():
    base = os.getenv("XDG_CACHE_HOME") or os.path.expanduser("~/.cache")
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
    os.replace(tmp, path)  # write then rename, so a crash never leaves half a file


# ---------- settings ----------

def load_settings():
    settings = copy.deepcopy(DEFAULT_SETTINGS)
    saved = read_json(config_file(), {})
    settings.update({k: v for k, v in saved.items() if k in DEFAULT_SETTINGS})
    if saved.get("think") and "effort" not in saved:  # from before effort levels existed
        settings["effort"] = "medium"
    if os.getenv("ASK_MODEL"):
        settings["model"] = os.environ["ASK_MODEL"]
    return settings


def save_settings(settings):
    write_json(config_file(), {k: settings[k] for k in DEFAULT_SETTINGS})


# ---------- memories ----------

def memories():
    return read_json(memory_file(), [])


def remember(text):
    items = memories()
    items.append(text.strip())
    write_json(memory_file(), items)
    return len(items)


def forget(which):
    """which is a 1-based number or 'all'. Returns the removed memories."""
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


# ---------- chats ----------

def chat_path(chat_id):
    return os.path.join(chats_dir(), chat_id + ".json")


def new_chat_id():
    base = cid = datetime.datetime.now().strftime("%Y-%m-%d_%H-%M-%S")
    n = 2
    while os.path.exists(chat_path(cid)):
        cid, n = f"{base}-{n}", n + 1
    return cid


def save_chat(chat_id, title, model, messages):
    now = datetime.datetime.now().isoformat(timespec="milliseconds")
    old = read_json(chat_path(chat_id), {})
    stored = []
    for m in messages:  # keep chat files small: note images instead of storing them
        m = dict(m)
        if m.pop("images", None):
            m["content"] = "[image attached] " + m.get("content", "")
        stored.append(m)
    write_json(chat_path(chat_id), {
        "title": old.get("title") or title or "untitled",
        "created": old.get("created") or now,
        "updated": now,
        "model": model,
        "messages": stored,
    })


def load_chat(chat_id):
    data = read_json(chat_path(chat_id), None)
    if data is None:
        raise FileNotFoundError(f"chat {chat_id} is missing")
    return data


def list_chats():
    """Saved chats, newest first, as (id, data) pairs."""
    try:
        names = [n for n in os.listdir(chats_dir()) if n.endswith(".json")]
    except OSError:
        return []
    chats = [(n[:-5], read_json(os.path.join(chats_dir(), n), {})) for n in names]
    # newest first; the id breaks ties (ids made in the same second get -2, -3... so later sorts higher)
    return sorted(chats, key=lambda c: (c[1].get("updated", ""), c[0]), reverse=True)


def delete_chat(chat_id):
    os.remove(chat_path(chat_id))
