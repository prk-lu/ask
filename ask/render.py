"""Showing replies nicely in the terminal: markdown through the `rich` library, and LaTeX
math turned into readable Unicode (a terminal can't typeset real fractions, but
\\frac{M c}{I} -> (M c)/I and \\sigma_{max} -> σₘₐₓ get you most of the way).
"""
import re, time

try:
    from rich.console import Console
    from rich.live import Live
    from rich.markdown import Markdown
    from rich.text import Text
except ImportError:  # ask still works, just without rich formatting
    Console = None


def available():
    return Console is not None


# ---------- LaTeX -> Unicode ----------

GREEK = dict(alpha="α", beta="β", gamma="γ", delta="δ", epsilon="ε", varepsilon="ε", zeta="ζ", eta="η",
             theta="θ", vartheta="ϑ", iota="ι", kappa="κ", lambda_="λ", mu="μ", nu="ν", xi="ξ", pi="π",
             rho="ρ", sigma="σ", tau="τ", upsilon="υ", phi="φ", varphi="φ", chi="χ", psi="ψ", omega="ω",
             Gamma="Γ", Delta="Δ", Theta="Θ", Lambda="Λ", Xi="Ξ", Pi="Π", Sigma="Σ", Phi="Φ", Psi="Ψ",
             Omega="Ω")
GREEK["lambda"] = GREEK.pop("lambda_")
SYMBOLS = dict(times="×", cdot="·", pm="±", mp="∓", div="÷", leq="≤", le="≤", geq="≥", ge="≥", neq="≠",
               ne="≠", approx="≈", equiv="≡", sim="∼", propto="∝", infty="∞", partial="∂", nabla="∇",
               sum="∑", prod="∏", int="∫", iint="∬", oint="∮", to="→", rightarrow="→", leftarrow="←",
               Rightarrow="⇒", Leftarrow="⇐", leftrightarrow="↔", iff="⇔", implies="⇒", mapsto="↦",
               **{"in": "∈"}, notin="∉", subset="⊂", cup="∪", cap="∩", forall="∀", exists="∃",
               degree="°", circ="∘", ldots="…", cdots="⋯", dots="…", angle="∠", perp="⊥",
               parallel="∥", hbar="ℏ", ell="ℓ", neg="¬", emptyset="∅", prime="′", star="⋆",
               langle="⟨", rangle="⟩", lfloor="⌊", rfloor="⌋", lceil="⌈", rceil="⌉")
FUNCTIONS = set("sin cos tan sec csc cot arcsin arccos arctan sinh cosh tanh log ln exp lim max min "
                "det sup inf arg deg gcd".split())
SPACES = {",": " ", ";": " ", ":": " ", "!": "", "quad": "  ", "qquad": "    ", " ": " "}
IGNORED = set("left right displaystyle textstyle big Big bigg Bigg limits nolimits".split())
TEXT_COMMANDS = set("text textrm textbf textit mathrm mathbf mathit mathsf mathcal mathbb "
                    "operatorname boldsymbol mbox".split())
ACCENTS = dict(hat="̂", bar="̄", overline="̄", vec="⃗", dot="̇",
               ddot="̈", tilde="̃")
SUPERSCRIPT = dict(zip("0123456789+-=()niaTbcdefghjklmoprstuvwxyz",
                       "⁰¹²³⁴⁵⁶⁷⁸⁹⁺⁻⁼⁽⁾ⁿⁱᵃᵀᵇᶜᵈᵉᶠᵍʰʲᵏˡᵐᵒᵖʳˢᵗᵘᵛʷˣʸᶻ"))
SUBSCRIPT = dict(zip("0123456789+-=()aehijklmnoprstuvx", "₀₁₂₃₄₅₆₇₈₉₊₋₌₍₎ₐₑₕᵢⱼₖₗₘₙₒₚᵣₛₜᵤᵥₓ"))


def _group(s, i):
    """The {...} group starting at s[i] -> (inside, index after it)."""
    depth = 0
    for j in range(i, len(s)):
        if s[j] == "{" and (j == 0 or s[j - 1] != "\\"):
            depth += 1
        elif s[j] == "}" and s[j - 1] != "\\":
            depth -= 1
            if depth == 0:
                return s[i + 1:j], j + 1
    return s[i + 1:], len(s)


def _argument(s, i, raw=False):
    """One argument: a {group}, a \\command or a single character -> (converted, index after)."""
    while i < len(s) and s[i] == " ":
        i += 1
    if i >= len(s):
        return "", i
    if s[i] == "{":
        inside, end = _group(s, i)
        return (inside if raw else math_to_unicode(inside)), end
    if s[i] == "\\":
        m = re.match(r"\\([A-Za-z]+|.)", s[i:])
        return math_to_unicode(m.group(0)), i + len(m.group(0))
    return s[i], i + 1


def _wrap(x):
    """Brackets around anything bigger than one simple term, so a/b stays unambiguous."""
    return x if re.fullmatch(r"[\w.′°⁰-⁹₀-₉]+|\(.*\)", x) else f"({x})"


def _script(x, table, mark):
    if mark == "^" and x in ("∘", "°", "\\circ"):
        return "°"
    if x and all(c in table for c in x):
        return "".join(table[c] for c in x)
    return mark + (x if len(x) == 1 else f"({x})")


def math_to_unicode(s):
    out, i = [], 0
    while i < len(s):
        c = s[i]
        if c == "\\":
            m = re.match(r"\\([A-Za-z]+|.)", s[i:])
            name = m.group(1)
            i += len(m.group(0))
            if name in GREEK:
                out.append(GREEK[name])
            elif name in SYMBOLS:
                out.append(SYMBOLS[name])
            elif name in ("frac", "dfrac", "tfrac"):
                top, i = _argument(s, i)
                bottom, i = _argument(s, i)
                out.append(f"{_wrap(top)}/{_wrap(bottom)}")
            elif name == "sqrt":
                root = ""
                if i < len(s) and s[i] == "[":
                    end = s.find("]", i)
                    root, i = s[i + 1:end], end + 1
                inside, i = _argument(s, i)
                out.append({"": "√", "3": "∛", "4": "∜"}.get(root, _script(root, SUPERSCRIPT, "^") + "√") + _wrap(inside))
            elif name in TEXT_COMMANDS:
                inside, i = _argument(s, i, raw=name.startswith("text") or name == "mbox")
                out.append(inside)
            elif name in ACCENTS:
                inside, i = _argument(s, i)
                out.append(inside + ACCENTS[name])
            elif name in FUNCTIONS:
                out.append(name + (" " if i < len(s) and (s[i].isalnum() or s[i] == "\\") else ""))
            elif name in SPACES:
                out.append(SPACES[name])
            elif name in IGNORED:
                pass
            elif name in ("begin", "end"):
                _, i = _argument(s, i)  # environment name, e.g. aligned
            elif name == "\\":
                out.append("\n")
            elif name in "{}%$#&_|":
                out.append(name)
            else:
                out.append(name)  # unknown command: show its name rather than nothing
        elif c in "^_":
            arg, i = _argument(s, i + 1)
            out.append(_script(arg, SUPERSCRIPT if c == "^" else SUBSCRIPT, c))
        elif c == "{":
            inside, i = _group(s, i)
            out.append(math_to_unicode(inside))
        elif c in "}&":
            i += 1
        elif c == "~":
            out.append(" ")
            i += 1
        else:
            out.append(c)
            i += 1
    return re.sub(r"[ \t]{2,}", " ", "".join(out)).strip()


_MD_SPECIAL = re.compile(r"([\\`*_\[\]<>|])")
_MATH = re.compile(
    r"\$\$(?P<d1>.+?)\$\$"                       # $$ display $$
    r"|\\\[(?P<d2>.+?)\\\]"                      # \[ display \]
    r"|\\\((?P<i1>.+?)\\\)"                      # \( inline \)
    r"|(?<![\\$\w])\$(?!\s)(?P<i2>[^$\n]+?)(?<![\s\\])\$(?!\d)",  # $inline$, but not $5 and $10
    re.S)
_CODE = re.compile(r"(```.*?(?:```|$)|`[^`\n]*`)", re.S)


def latex_to_unicode(text):
    """Turn the LaTeX math in a markdown reply into Unicode, leaving code untouched."""
    def convert(m):
        display = m.group("d1") or m.group("d2")
        body = _MD_SPECIAL.sub(r"\\\1", math_to_unicode(display or m.group("i1") or m.group("i2")))
        return f"\n\n{body}\n\n" if display else body

    parts = _CODE.split(text)  # odd items are code
    return "".join(p if n % 2 else _MATH.sub(convert, p) for n, p in enumerate(parts))


# ---------- streaming markdown ----------

def block_end(text, start):
    """Index just after the last finished block (a blank line outside code and display math)."""
    pos, cut, fence, math = start, start, False, False
    while True:
        newline = text.find("\n", pos)
        if newline == -1:
            return cut
        line = text[pos:newline].strip()
        if line.startswith(("```", "~~~")):
            fence = not fence
        elif not fence and line.count("$$") % 2:
            math = not math
        elif not line and not fence and not math and pos > start:
            cut = newline + 1
        pos = newline + 1


class MarkdownStream:
    """Shows a reply as it streams in: finished blocks are printed for good, and the block
    still being written is redrawn in place until it's done."""

    REDRAW = 0.05  # seconds between redraws of the unfinished block

    def __init__(self, console=None, color=True):
        self.console = console or Console(highlight=False, color_system="auto" if color else None)
        self.text, self.done, self.live, self.last = "", 0, None, 0.0

    def _render(self, text):
        return Markdown(latex_to_unicode(text), code_theme="monokai", hyperlinks=False)

    def add(self, token):
        self.text += token
        cut = block_end(self.text, self.done)
        if cut > self.done:
            self._stop_live()
            self._print_block(self.text[self.done:cut])
            self.console.print()  # exactly one blank line between blocks
            self.done = cut
        rest = self.text[self.done:]
        if rest.strip() and time.monotonic() - self.last > self.REDRAW:
            if self.live is None:
                self.live = Live(console=self.console, auto_refresh=False, transient=True,
                                 vertical_overflow="visible")
                self.live.start()
            self.live.update(self._render(rest), refresh=True)
            self.last = time.monotonic()

    def _print_block(self, text):
        with self.console.capture() as captured:
            self.console.print(self._render(text))
        lines = captured.get().split("\n")
        blank = lambda line: not re.sub(r"\x1b\[[0-9;]*m", "", line).strip()
        while lines and blank(lines[0]):
            lines.pop(0)
        while lines and blank(lines[-1]):
            lines.pop()
        self.console.print(Text.from_ansi("\n".join(lines)))

    def _stop_live(self):
        if self.live:
            self.live.stop()
            self.live = None

    def finish(self):
        self._stop_live()
        rest = self.text[self.done:]
        if rest.strip():
            self._print_block(rest)
        self.done = len(self.text)
