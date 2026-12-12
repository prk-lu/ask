"""Making PDFs. The model writes markdown (with LaTeX math), and this turns it into a
typeset document with Typst: proper fonts, real equations, tables and highlighted code.

markdown --(markdown-it)--> Typst markup --(typst)--> PDF

If an equation uses LaTeX this converter doesn't know, it's shown as readable Unicode
instead, so a PDF always gets made.
"""
import datetime, os, re, tempfile

from markdown_it import MarkdownIt
from markdown_it.tree import SyntaxTreeNode

from . import render, tools

try:
    import typst
except ImportError:  # ask still works, just without PDFs
    typst = None

PDF_TOOL = tools.Tool(
    "create_pdf", "making a PDF",
    "Make a nicely typeset PDF document (notes, a cheat sheet, a handout, a report) and save it for "
    "the user. Write the content in markdown: headings, paragraphs, lists, tables, code blocks and "
    "LaTeX math in $...$ or $$...$$. Don't repeat the document in your reply; say what you made.",
    {"title": "the document's title", "content": "the whole document in markdown, without the title"}, None)


def available():
    return typst is not None


# ---------- LaTeX math -> Typst math ----------

class UnknownLatex(ValueError):
    pass


SYMBOLS = {**render.SYMBOLS, **render.GREEK, "varepsilon": "ε", "vartheta": "ϑ", "varphi": "φ"}
OPERATORS = set(render.FUNCTIONS)  # sin, log, max... are named operators in Typst too
ACCENTS = dict(hat="hat", bar="overline", overline="overline", vec="arrow", dot="dot",
               ddot="dot.double", tilde="tilde", underline="underline")
STYLES = dict(mathbf="bold", boldsymbol="bold", mathit="italic", mathcal="cal", mathbb="bb")
SPACING = {",": " thin ", ";": " med ", ":": " med ", "!": "", "quad": " quad ", "qquad": " wide ", " ": " "}
SKIPPED = render.IGNORED


def _quote(text):
    return '"' + text.replace("\\", "\\\\").replace('"', '\\"') + '"'


def _argument(s, i, script=False):
    while i < len(s) and s[i] == " ":
        i += 1
    if i >= len(s):
        return "", i
    if s[i] == "{":
        inside, end = render._group(s, i)
        raw = inside
    elif s[i] == "\\":
        m = re.match(r"\\([A-Za-z]+|.)", s[i:])
        raw, end = m.group(0), i + len(m.group(0))
    else:
        raw, end = s[i], i + 1
    if script and re.fullmatch(r"[A-Za-z]{2,}", raw.strip()):
        return _quote(raw.strip()), end  # sigma_{max}: max is a word, not m·a·x
    return latex_to_typst(raw), end


def latex_to_typst(s):
    out, i = [], 0
    while i < len(s):
        c = s[i]
        if c == "\\":
            m = re.match(r"\\([A-Za-z]+|.)", s[i:])
            name = m.group(1)
            i += len(m.group(0))
            if name in SYMBOLS:
                out.append(f" {SYMBOLS[name]} ")
            elif name in ("frac", "dfrac", "tfrac"):
                top, i = _argument(s, i)
                bottom, i = _argument(s, i)
                out.append(f"frac({top}, {bottom})")
            elif name == "sqrt":
                if i < len(s) and s[i] == "[":
                    end = s.find("]", i)
                    index, i = latex_to_typst(s[i + 1:end]), end + 1
                    inside, i = _argument(s, i)
                    out.append(f"root({index}, {inside})")
                else:
                    inside, i = _argument(s, i)
                    out.append(f"sqrt({inside})")
            elif name in ("text", "textrm", "textit", "mbox", "textbf"):
                inside, i = render._group(s, i) if i < len(s) and s[i] == "{" else (s[i:i + 1], i + 1)
                out.append(_quote(inside))
            elif name in ("mathrm", "operatorname"):
                inside, i = render._group(s, i) if i < len(s) and s[i] == "{" else (s[i:i + 1], i + 1)
                out.append(f"upright({_quote(inside)})")
            elif name in STYLES:
                inside, i = _argument(s, i)
                out.append(f"{STYLES[name]}({inside})")
            elif name in ACCENTS:
                inside, i = _argument(s, i)
                out.append(f"{ACCENTS[name]}({inside})")
            elif name in OPERATORS:
                out.append(f" {name} ")
            elif name in SPACING:
                out.append(SPACING[name])
            elif name in SKIPPED:
                pass
            elif name in ("begin", "end"):
                env, i = render._group(s, i) if i < len(s) and s[i] == "{" else ("", i)
                if env.strip("*") not in ("aligned", "align", "gathered", "split", "equation"):
                    raise UnknownLatex(env)  # matrices and cases need more than this converter does
            elif name == "\\":
                out.append(" \\ ")
            elif name in "{}%$#&_|":
                out.append({"{": "{", "}": "}", "|": "||"}.get(name, name) if name in "{}|" else "\\" + name)
            else:
                raise UnknownLatex(name)
        elif c in "^_":
            arg, i = _argument(s, i + 1, script=True)
            if out:
                out[-1] = out[-1].rstrip()  # keep it attached to what it belongs to
            out.append(f"{c}({arg})")
        elif c == "{":
            inside, i = render._group(s, i)
            out.append(latex_to_typst(inside))
        elif c.isalpha() and c.isascii():
            word = re.match(r"[A-Za-z]+", s[i:]).group(0)
            i += len(word)
            out.append(f" {word} " if word in OPERATORS else " " + " ".join(word) + " ")
        elif c == "/":
            out.append(" \\/ ")
            i += 1
        elif c in '"#$':
            out.append("\\" + c)
            i += 1
        elif c == "~":
            out.append(" ")
            i += 1
        elif c == "}":
            i += 1
        else:
            out.append(c)
            i += 1
    return re.sub(r" {2,}", " ", "".join(out)).strip()


def math(latex, display):
    try:
        body = latex_to_typst(latex)
    except UnknownLatex:
        body = _quote(render.math_to_unicode(latex).replace("\n", "; "))  # still readable, just not typeset
    return f"$ {body} $" if display else f"${body}$"


# ---------- markdown -> Typst markup ----------

_ESCAPE = re.compile(r"([\\#$*_`<>@\[\]~/=+-])")


def escape(text):
    return _ESCAPE.sub(r"\\\1", text)


def _string(text):
    return '"' + text.replace("\\", "\\\\").replace('"', '\\"').replace("\n", "\\n") + '"'


class Converter:
    def __init__(self, maths, grid=False):
        self.maths = maths  # placeholder -> Typst math
        self.grid = grid    # plain grid tables (minimal style) instead of ruled, striped ones

    def inline(self, node):
        out = []
        for child in node.children:
            t = child.type
            if t == "text":
                out.append(self.text(child.content))
            elif t == "strong":
                out.append(f"#strong[{self.inline(child)}];")
            elif t == "em":
                out.append(f"#emph[{self.inline(child)}];")
            elif t == "s":
                out.append(f"#strike[{self.inline(child)}];")
            elif t == "code_inline":
                out.append(f"#raw({_string(child.content)});")
            elif t == "link":
                out.append(f"#link({_string(child.attrs.get('href', ''))})[{self.inline(child)}];")
            elif t == "softbreak":
                out.append(" ")
            elif t == "hardbreak":
                out.append("#linebreak();")
            elif t == "image":
                out.append(f"#emph[{self.text(child.content or 'image')}];")
            else:
                out.append(self.text(child.content or ""))
        return "".join(out)

    def text(self, content):
        parts = re.split(r"(MATHX\d+X)", content)
        return "".join(self.maths.get(p, "") if p in self.maths else escape(p) for p in parts)

    def blocks(self, nodes):
        return "\n\n".join(b for b in (self.block(n) for n in nodes) if b)

    def block(self, node):
        t = node.type
        if t == "heading":
            level = min(int(node.tag[1]), 3)
            return "=" * level + " " + self.inline(node.children[0])
        if t == "paragraph":
            inline = node.children[0]
            only = inline.content.strip()
            if only in self.maths and self.maths[only].startswith("$ "):
                return self.maths[only]  # a display equation on its own line
            return re.sub(r"^(\d+)\.", r"\1\\.", self.inline(inline))  # "2026. A year" isn't a list
        if t in ("bullet_list", "ordered_list"):
            items = ", ".join(f"[{self.blocks(item.children)}]" for item in node.children)
            if t == "ordered_list":
                start = int(node.attrs.get("start", 1) or 1)
                return f"#enum(start: {start}, {items})"
            return f"#list({items})"
        if t in ("fence", "code_block"):
            lang = (node.info or "").split()[0] if t == "fence" and node.info else ""
            code = node.content.rstrip("\n")
            return f"#raw(block: true, lang: {_string(lang) if lang else 'none'}, {_string(code)})"
        if t == "blockquote":
            return f"#quote(block: true)[{self.blocks(node.children)}]"
        if t == "hr":
            return "#line(length: 100%, stroke: 0.5pt + luma(200))"
        if t == "table":
            return self.table(node)
        if t == "html_block":
            return escape(node.content)
        return self.blocks(node.children) if node.children else ""

    def table(self, node):
        rows = [tr for section in node.children for tr in section.children]
        if not rows:
            return ""
        columns = len(rows[0].children)
        aligns = []
        for cell in rows[0].children:
            style = cell.attrs.get("style", "") or ""
            aligns.append("center" if "center" in style else "right" if "right" in style else "left")
        cells = []
        for r, tr in enumerate(rows):
            for cell in tr.children[:columns]:
                content = self.inline(cell.children[0]) if cell.children else ""
                cells.append(f"[{content}]")
            cells += ["[]"] * (columns - len(tr.children))
        last = len(rows) - 1
        if self.grid:
            return (f"#table(columns: {columns}, align: ({', '.join(aligns)}), stroke: 0.5pt + black,\n"
                    f"  table.header({', '.join(cells[:columns])}),\n  {', '.join(cells[columns:])})")
        return (f"#table(columns: {columns}, align: ({', '.join(aligns)}),\n"
                f"  stroke: (x, y) => (top: if y == 0 {{ 0.9pt + ink }} else if y == 1 {{ 0.5pt + ink }},"
                f" bottom: if y == {last} {{ 0.9pt + ink }}),\n"
                f"  fill: (x, y) => if y == 0 {{ head }} else if calc.even(y) {{ zebra }},\n"
                f"  table.header({', '.join(cells[:columns])}),\n  {', '.join(cells[columns:])})")


_MATH = re.compile(r"\$\$(?P<d1>.+?)\$\$|\\\[(?P<d2>.+?)\\\]|\\\((?P<i1>.+?)\\\)"
                   r"|(?<![\\$\w])\$(?!\s)(?P<i2>[^$\n]+?)(?<![\s\\])\$(?!\d)", re.S)
_CODE = re.compile(r"(```.*?(?:```|$)|`[^`\n]*`)", re.S)


def markdown_to_typst(markdown, plain_math=False, grid=False):
    """Typst markup for a markdown document. plain_math shows every equation as Unicode text."""
    maths = {}

    def hold(m):
        display = m.group("d1") or m.group("d2")
        latex = display or m.group("i1") or m.group("i2")
        key = f"MATHX{len(maths)}X"
        maths[key] = (f"#{_string(render.math_to_unicode(latex).replace(chr(10), '; '))};" if plain_math
                      else math(latex, bool(display)))
        return f"\n\n{key}\n\n" if display else key

    parts = _CODE.split(markdown)  # math is only looked for outside code
    held = "".join(p if n % 2 else _MATH.sub(hold, p) for n, p in enumerate(parts))
    md = MarkdownIt("commonmark", {"html": False}).enable(["table", "strikethrough"])
    return Converter(maths, grid).blocks(SyntaxTreeNode(md.parse(held)).children)


# ---------- the document ----------

TEMPLATE = r"""
#let ink = rgb("#1f3b57")
#let accent = rgb("#2b6cb0")
#let head = rgb("#edf2f7")
#let zebra = rgb("#f7fafc")
#set document(title: TITLE, author: "ask")
#set page(paper: "us-letter", margin: (x: 2.3cm, top: 2.3cm, bottom: 2.2cm),
  header: context { if counter(page).get().first() > 1 {
    set text(8.5pt, fill: luma(140)); TITLE; h(1fr); DATE } },
  footer: context { set text(8.5pt, fill: luma(140)); h(1fr); counter(page).display("1 / 1", both: true); h(1fr) })
#set text(font: "Libertinus Serif", size: 11pt, lang: "en", fill: luma(25))
#set par(justify: true, leading: 0.64em, spacing: 1.1em)
#show math.equation: set text(font: "New Computer Modern Math")
#show math.equation.where(block: true): set block(spacing: 1.1em)
#show heading: set text(fill: ink)
#show heading.where(level: 1): it => block(above: 1.5em, below: 0.75em, sticky: true)[
  #text(15pt, weight: "bold", it.body) #v(-0.55em) #line(length: 100%, stroke: 0.6pt + luma(215))]
#show heading.where(level: 2): it => block(above: 1.3em, below: 0.6em, sticky: true, text(12.5pt, weight: "bold", it.body))
#show heading.where(level: 3): it => block(above: 1.1em, below: 0.5em, sticky: true,
  text(11pt, weight: "bold", style: "italic", it.body))
#show raw: set text(font: "DejaVu Sans Mono", size: 8.8pt)
#show raw.where(block: false): box.with(fill: luma(242), inset: (x: 3pt), outset: (y: 3pt), radius: 2pt)
#show raw.where(block: true): block.with(fill: luma(247), inset: 10pt, radius: 4pt, width: 100%,
  stroke: 0.5pt + luma(225))
#show link: set text(fill: accent)
#set list(indent: 0.5em, body-indent: 0.6em, marker: ([•], [‣], [–]))
#set enum(indent: 0.5em, body-indent: 0.6em)
#set table(inset: (x: 8pt, y: 5.5pt))
#show table: set text(10pt)
#show table: set par(justify: false)
#show table.cell.where(y: 0): set text(weight: "bold", fill: ink)
#show quote.where(block: true): it => block(stroke: (left: 2.5pt + accent), inset: (left: 12pt, y: 4pt),
  fill: zebra, width: 100%, it.body)

#block(width: 100%, below: 1.4em)[
  #text(23pt, weight: "bold", fill: ink, TITLE)
  #v(-0.6em)
  #text(9pt, fill: luma(120))[#DATE · Made with ask#BYLINE]
  #v(-0.4em)
  #line(length: 100%, stroke: 1.2pt + accent)
]

"""


# Like a new Word document: Calibri-style text, black headings, simple grid tables, no decoration.
# Uses the computer's fonts: Calibri or Aptos if installed, else Carlito (a free Calibri look-alike:
# sudo apt install fonts-crosextra-carlito), else whatever sans-serif font is there.
MINIMAL = r"""
#let ink = black
#let head = none
#let zebra = none
#set document(title: TITLE, author: "ask")
#set page(paper: "us-letter", margin: 2.54cm)
#set text(font: ("Aptos", "Calibri", "Carlito", "Liberation Sans", "DejaVu Sans"), size: 11pt, lang: "en")
#set par(justify: false, leading: 0.6em, spacing: 0.9em)
#show math.equation: set text(font: ("Cambria Math", "New Computer Modern Math"))
#show heading: set text(weight: "bold")
#show heading.where(level: 1): it => block(above: 1.4em, below: 0.6em, sticky: true, text(16pt, it.body))
#show heading.where(level: 2): it => block(above: 1.2em, below: 0.5em, sticky: true, text(13pt, it.body))
#show heading.where(level: 3): it => block(above: 1em, below: 0.4em, sticky: true, text(11pt, it.body))
#show raw: set text(font: ("Consolas", "Liberation Mono", "DejaVu Sans Mono"), size: 9.5pt)
#show raw.where(block: true): block.with(fill: luma(246), inset: 8pt, width: 100%)
#show link: it => underline(text(fill: rgb("#0563c1"), it))
#set table(inset: (x: 6pt, y: 4pt))
#show table: set par(justify: false)
#show table.cell.where(y: 0): set text(weight: "bold")
#show quote.where(block: true): it => pad(left: 1.5em, emph(it.body))

#block(below: 1em, text(26pt, TITLE))

"""
STYLES = {"classic": TEMPLATE, "minimal": MINIMAL}


def document(title, markdown, byline="", plain_math=False, style="minimal"):
    body = markdown_to_typst(markdown, plain_math, grid=style == "minimal")
    date = datetime.date.today().strftime("%B %-d, %Y")
    head = (STYLES.get(style, MINIMAL).replace("BYLINE", f'[ ({escape(byline)})]' if byline else '[]')
            .replace("TITLE", _string(title)).replace("DATE", _string(date)))
    return head + body + "\n"


def _strip_title(title, markdown):
    """Models often repeat the title as a first heading; the title block already shows it."""
    first, _, rest = markdown.lstrip().partition("\n")
    if re.fullmatch(r"#{1,2}\s+(.*)", first.strip()) and first.strip("# ").strip().lower() == title.strip().lower():
        return rest
    return markdown


def slug(title):
    s = re.sub(r"[^A-Za-z0-9]+", "-", title).strip("-").lower()
    return s[:60] or "document"


def make_pdf(title, markdown, folder, byline="", style="minimal"):
    """Typeset and save a PDF. Returns (path, pages)."""
    if not available():
        raise RuntimeError("making PDFs needs the typst package: pip install typst")
    title = title.strip() or "Document"
    markdown = _strip_title(title, markdown)
    os.makedirs(folder, exist_ok=True)
    path, n = os.path.join(folder, slug(title) + ".pdf"), 2
    while os.path.exists(path):
        path = os.path.join(folder, f"{slug(title)}-{n}.pdf")
        n += 1
    with tempfile.TemporaryDirectory() as tmp:
        source = os.path.join(tmp, "doc.typ")
        pdf, last_error = None, None
        for plain_math in (False, True):  # if typeset equations fail, show them as text instead
            with open(source, "w", encoding="utf-8") as f:
                f.write(document(title, markdown, byline, plain_math, style))
            try:  # classic uses only Typst's own fonts; minimal looks for Calibri-like ones on the computer
                pdf = typst.compile(source, ignore_system_fonts=style == "classic")
                break
            except Exception as e:  # typst raises its own error types
                last_error = e
        if pdf is None:
            raise RuntimeError(f"couldn't typeset the PDF: {str(last_error).strip()[:300]}")
    with open(path, "wb") as f:
        f.write(pdf)
    pages = len(re.findall(rb"/Type\s*/Page(?![a-zA-Z])", pdf)) or 1
    return path, pages
