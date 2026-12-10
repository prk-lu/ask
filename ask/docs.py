"""Your document library: a folder of folders (one per course, project...) that the model
can search.

library   the folder you drop things into, e.g. /mnt/media/school (setting "library")
folder    the one in use right now, relative to the library or a full path (setting "folder")

Text is pulled out of PDFs, Word files, slides and plain text, cached on disk so each file
is only read once, split into short passages, and searched by keyword (BM25, the classic
search-engine ranking). No embeddings or extra models are needed.
"""
import hashlib, math, os, re, subprocess, zipfile
from collections import Counter
from dataclasses import dataclass, field
from xml.etree import ElementTree

from . import storage, tools

DOC_TYPES = (".pdf", ".docx", ".pptx", ".txt", ".md", ".csv", ".tex")
PASSAGE_CHARS = 1500    # size of one search result
MAX_FILES = 2000        # don't wander through a whole disk by accident
MAX_XML_BYTES = 50_000_000
CACHE_VERSION = 1

SEARCH_TOOL = tools.Tool(
    "search_docs", "searching your files",
    "Search the user's own files (lecture notes, slides, assignments, papers) in the folder "
    "they picked. Returns the best matching passages with file names and page numbers. Use "
    "specific keywords from the topic, and search again with other words if nothing fits.",
    {"query": "keywords to look for, e.g. 'beam deflection cantilever'"}, None)


# ---------- choosing folders ----------

def resolve(settings):
    """Full path of the folder in use, or None."""
    folder = settings.get("folder") or ""
    if not folder:
        return None
    if not os.path.isabs(folder):
        if not settings.get("library"):
            return None
        folder = os.path.join(settings["library"], folder)
    return os.path.normpath(folder)


def display_name(settings):
    folder = settings.get("folder") or ""
    return "your whole library" if folder == "." else folder


def subfolders(library):
    try:
        return sorted((e.name for e in os.scandir(library)
                       if e.is_dir() and not e.name.startswith(".")), key=str.lower)
    except OSError:
        return []


def find_folder(settings, name):
    """Turn what the user typed into the value to store: a name inside the library,
    '.' for the whole library, '' for none, or a full path."""
    name = name.strip().rstrip("/")
    if name.lower() in ("off", "none", ""):
        return ""
    library = settings.get("library") or ""
    path = os.path.expanduser(name)
    if os.path.isabs(path):
        if not os.path.isdir(path):
            raise RuntimeError(f"{path} isn't a folder")
        path = os.path.normpath(path)
        if library and os.path.normpath(library) == path:
            return "."
        if library and path.startswith(os.path.normpath(library) + os.sep):
            return os.path.relpath(path, library)
        return path
    if not library:
        raise RuntimeError("set your library folder first with /library PATH, or give a full path")
    if name.lower() in ("all", "."):
        return "."
    if os.path.isdir(os.path.join(library, name)):
        return os.path.normpath(name)
    folders = subfolders(library)
    if name.isdigit() and 1 <= int(name) <= len(folders):
        return folders[int(name) - 1]
    matches = [f for f in folders if f.lower() == name.lower()] or \
              [f for f in folders if f.lower().startswith(name.lower())]
    if len(matches) == 1:
        return matches[0]
    if len(matches) > 1:
        raise RuntimeError(f"{name} could be {', '.join(matches)}. Be more specific")
    raise RuntimeError(f"there's no folder called {name} in {library}. Type /use to see them")


def scan(folder):
    """(files we can read, files we can't), as paths relative to folder."""
    readable, other = [], []
    for root, dirs, files in os.walk(folder):
        dirs[:] = sorted(d for d in dirs if not d.startswith("."))
        for f in sorted(files):
            if f.startswith((".", "~$")):  # hidden files and Office lock files
                continue
            rel = os.path.relpath(os.path.join(root, f), folder)
            (readable if f.lower().endswith(DOC_TYPES) else other).append(rel)
            if len(readable) >= MAX_FILES:
                return readable, other
    return readable, other


# ---------- reading files ----------

W = "{http://schemas.openxmlformats.org/wordprocessingml/2006/main}"
A = "{http://schemas.openxmlformats.org/drawingml/2006/main}"


def _xml(z, name):
    if z.getinfo(name).file_size > MAX_XML_BYTES:
        raise RuntimeError("too big to read")
    return ElementTree.fromstring(z.read(name))


def _pdf(path):
    try:
        out = subprocess.run(["pdftotext", path, "-"], capture_output=True, text=True,
                             check=True, timeout=300).stdout
    except FileNotFoundError:
        raise RuntimeError("reading PDFs needs pdftotext: sudo apt install poppler-utils")
    except subprocess.CalledProcessError as e:
        raise RuntimeError(e.stderr.strip() or "pdftotext couldn't read it")
    except subprocess.TimeoutExpired:
        raise RuntimeError("took too long to read")
    pages = [(f"p. {i}", text) for i, text in enumerate(out.split("\f"), 1) if text.strip()]
    if not pages:
        raise RuntimeError("no text found (it may be scanned images)")
    return pages


def _docx(path):
    with zipfile.ZipFile(path) as z:
        root = _xml(z, "word/document.xml")
    lines = []
    for p in root.iter(W + "p"):
        bits = []
        for el in p.iter():
            if el.tag == W + "t":
                bits.append(el.text or "")
            elif el.tag == W + "tab":
                bits.append("\t")
            elif el.tag in (W + "br", W + "cr"):
                bits.append("\n")
        lines.append("".join(bits))
    return [("", "\n".join(lines))]


def _pptx(path):
    pages = []
    with zipfile.ZipFile(path) as z:
        slides = [n for n in z.namelist() if re.fullmatch(r"ppt/slides/slide\d+\.xml", n)]
        for name in sorted(slides, key=lambda n: int(re.findall(r"\d+", n)[-1])):
            root = _xml(z, name)
            lines = ["".join(t.text or "" for t in p.iter(A + "t")) for p in root.iter(A + "p")]
            text = "\n".join(line for line in lines if line.strip())
            if text:
                pages.append((f"slide {re.findall(r'[0-9]+', name)[-1]}", text))
    return pages


def _plain(path):
    with open(path, "rb") as f:
        raw = f.read()
    if b"\0" in raw[:4096]:
        raise RuntimeError("looks like a binary file")
    return [("", raw.decode("utf-8", errors="replace"))]


def extract(path):
    """[(label, text), ...] where label is a page or slide number, or '' for the whole file."""
    ext = os.path.splitext(path)[1].lower()
    try:
        reader = {".pdf": _pdf, ".docx": _docx, ".pptx": _pptx}.get(ext, _plain)
        return reader(path)
    except (zipfile.BadZipFile, KeyError, ElementTree.ParseError):
        raise RuntimeError("the file looks damaged")


def _cache_file(path):
    return os.path.join(storage.cache_dir(), "docs", hashlib.sha1(path.encode()).hexdigest() + ".json")


def _signature(path):
    st = os.stat(path)
    return [st.st_mtime_ns, st.st_size]


def cached_pages(path, signature):
    data = storage.read_json(_cache_file(path), None)
    if data and data.get("v") == CACHE_VERSION and data.get("sig") == signature:
        return [tuple(p) for p in data["pages"]]
    return None


def read_pages(path):
    """Like extract, but each file is only read once until it changes."""
    sig = _signature(path)
    pages = cached_pages(path, sig)
    if pages is None:
        pages = extract(path)
        storage.write_json(_cache_file(path), {"v": CACHE_VERSION, "sig": sig, "path": path,
                                               "pages": pages})
    return pages


# ---------- passages and search ----------

STOPWORDS = set("""a about an and are as at be been but by can could did do does for from had has
have how i if in into is it its me my no not of on or our so than that the their them then there
these they this those to was we were what when where which who why will with would you your""".split())


def words(text):
    out = []
    for w in re.findall(r"[a-z0-9]+", text.lower()):
        if w in STOPWORDS or (len(w) == 1 and not w.isdigit()):
            continue
        if len(w) > 3 and w.endswith("s") and not w.endswith("ss"):
            w = w[:-1]  # rough plural folding: forces -> force
        out.append(w)
    return out


def split_text(text, size=PASSAGE_CHARS):
    """Split into passages of about `size` characters, breaking between lines where possible."""
    text = re.sub(r"[ \t]+", " ", text)
    pieces = []
    for line in text.splitlines():
        line = line.strip()
        while len(line) > size:
            cut = line.rfind(" ", 0, size)
            cut = cut if cut > size // 2 else size
            pieces.append(line[:cut])
            line = line[cut:].strip()
        pieces.append(line)
    passages, current = [], ""
    for piece in pieces:
        if current and len(current) + len(piece) + 1 > size:
            passages.append(current.strip())
            current = ""
        current += piece + "\n"
    if current.strip():
        passages.append(current.strip())
    return [p for p in passages if p]


@dataclass
class Passage:
    file: str       # relative to the folder
    label: str      # page or slide, may be empty
    text: str
    counts: Counter = field(repr=False)
    length: int = 0

    @property
    def where(self):
        return f"{self.file}, {self.label}" if self.label else self.file


class Library:
    """Passages from one folder, kept in memory between searches.
    Changed or new files are re-read; removed files drop out."""

    def __init__(self):
        self.folder = None
        self.files = {}      # relative path -> (signature, [Passage])
        self.problems = {}   # relative path -> why it couldn't be read
        self.other = []      # files of types we don't read

    def refresh(self, folder, on_progress=None):
        if folder != self.folder:
            self.folder, self.files, self.problems = folder, {}, {}
        readable, self.other = scan(folder)
        todo = []
        for rel in readable:
            try:
                sig = _signature(os.path.join(folder, rel))
            except OSError:
                continue
            if rel not in self.files or self.files[rel][0] != sig:
                todo.append((rel, sig))
        for i, (rel, sig) in enumerate(todo, 1):
            path = os.path.join(folder, rel)
            if on_progress and cached_pages(path, sig) is None:
                on_progress(i, len(todo), rel)
            try:
                pages = read_pages(path)
            except (OSError, RuntimeError) as e:
                self.problems[rel] = str(e)
                self.files.pop(rel, None)
                continue
            self.problems.pop(rel, None)
            passages = []
            for label, text in pages:
                for chunk in split_text(text):
                    counts = Counter(words(chunk))
                    passages.append(Passage(rel, label, chunk, counts, sum(counts.values())))
            self.files[rel] = (sig, passages)
        keep = set(readable)
        for rel in list(self.files):
            if rel not in keep:
                del self.files[rel]
        for rel in list(self.problems):
            if rel not in keep:
                del self.problems[rel]

    def passages(self):
        return [p for _, ps in self.files.values() for p in ps]

    def total_chars(self):
        return sum(len(p.text) for p in self.passages())

    def full_text(self, rel):
        out = []
        for p in self.files[rel][1]:
            out.append(f"[{p.label}]\n{p.text}" if p.label else p.text)
        return "\n\n".join(out)

    def search(self, query, k=5):
        terms = set(words(query))
        passages = self.passages()
        if not terms or not passages:
            return []
        n = len(passages)
        avg = sum(p.length for p in passages) / n or 1
        idf = {}
        for t in terms:
            df = sum(1 for p in passages if t in p.counts)
            idf[t] = math.log(1 + (n - df + 0.5) / (df + 0.5))
        k1, b = 1.2, 0.75
        scored = []
        name_words = {}
        for p in passages:
            score = 0.0
            for t in terms:
                tf = p.counts.get(t, 0)
                if tf:
                    score += idf[t] * tf * (k1 + 1) / (tf + k1 * (1 - b + b * p.length / avg))
            if score:
                if p.file not in name_words:
                    name_words[p.file] = set(words(p.file))
                score += 0.5 * sum(idf[t] for t in terms & name_words[p.file])  # "lecture 5" etc.
                scored.append((score, p))
        scored.sort(key=lambda s: -s[0])
        return [p for _, p in scored[:k]]


def format_results(results, folder_name, query):
    if not results:
        return (f"Nothing in {folder_name} matched '{query}'. Try other keywords, for example "
                "words that would appear in the notes themselves.")
    return "\n\n".join(f"[{i}] {p.where}\n{p.text}" for i, p in enumerate(results, 1))
