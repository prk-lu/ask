"""Reading files and images that you attach to a message."""
import base64, os, subprocess

IMAGE_TYPES = (".png", ".jpg", ".jpeg", ".webp", ".gif")


def fit_text(text, max_chars):
    """Trim text to max_chars. Returns (text, note)."""
    tokens = len(text) // 4  # roughly 4 characters per token
    if len(text) <= max_chars:
        return text, f"~{tokens:,} tokens"
    return (text[:max_chars] + "\n[...rest cut off to fit...]",
            f"~{tokens:,} tokens, cut to ~{max_chars // 4:,}. Raise /ctx to fit more")


def read_file(path, max_chars):
    """Return (name, text, note) for a text, PDF, Word or PowerPoint file."""
    path = os.path.expanduser(path)
    name = os.path.basename(path)
    if path.lower().endswith((".docx", ".pptx")):
        from .docs import extract  # Word and PowerPoint files
        text = "\n\n".join(f"[{label}]\n{t}" if label else t for label, t in extract(path))
    elif path.lower().endswith(".pdf"):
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
    return (name, *fit_text(text, max_chars))


def read_image(path):
    """Return (name, base64 data)."""
    path = os.path.expanduser(path)
    if not path.lower().endswith(IMAGE_TYPES):
        raise RuntimeError("images must be png, jpg, webp or gif")
    with open(path, "rb") as f:
        return os.path.basename(path), base64.b64encode(f.read()).decode()
