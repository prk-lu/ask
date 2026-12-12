import io, unittest

from helpers import AskTestCase  # noqa: F401 (sets up the import path)
from ask import render
from ask.render import block_end, latex_to_unicode, math_to_unicode


class TestMath(unittest.TestCase):
    def test_engineering_formulas(self):
        cases = {
            r"\sigma_{max} = \frac{M c}{I}": "σₘₐₓ = (M c)/I",
            r"\delta = \frac{P L^3}{3 E I}": "δ = (P L³)/(3 E I)",
            r"\sqrt{b^2 - 4ac}": "√(b² - 4ac)",
            r"\Delta T = 50^\circ C": "Δ T = 50° C",
            r"\text{Re} = \frac{\rho v D}{\mu}": "Re = (ρ v D)/μ",
            r"\sin\theta \approx \theta": "sin θ ≈ θ",
            r"F_{y}": "F_y",               # no subscript y in Unicode, so keep it readable
            r"x^{a+q}": "x^(a+q)",
        }
        for latex, expected in cases.items():
            self.assertEqual(math_to_unicode(latex), expected, latex)

    def test_finds_math_but_not_money_or_code(self):
        text = "It costs $5 and $10. Stress is $\\sigma = F/A$.\n\n$$E = mc^2$$\n\n`$HOME` stays"
        out = latex_to_unicode(text)
        self.assertIn("$5 and $10", out)
        self.assertIn("Stress is σ = F/A.", out)
        self.assertIn("\n\nE = mc²\n\n", out)
        self.assertIn("`$HOME` stays", out)
        self.assertIn("F\\_y", latex_to_unicode("$F_{y}$"))  # escaped so markdown doesn't eat it


class TestStreaming(unittest.TestCase):
    def test_block_boundaries(self):
        self.assertEqual(block_end("one\n\ntwo", 0), 5)
        self.assertEqual(block_end("```\na\n\nb\n```\n\nc", 0), 14)  # not inside the code block
        self.assertEqual(block_end("partial line", 0), 0)

    def test_renders_markdown_without_raw_symbols(self):
        out = io.StringIO()
        console = render.Console(file=out, force_terminal=False, width=60, color_system=None)
        stream = render.MarkdownStream(console)
        for token in ["# Beam", "s\n\nThe **max", " stress** is $\\sigma", " = Mc/I$.\n\n",
                      "- one\n- two\n\n```python\nprint(1)\n```\n"]:
            stream.add(token)
        stream.finish()
        text = out.getvalue()
        self.assertIn("Beams", text)
        self.assertIn("max stress is σ = Mc/I.", text)
        self.assertNotIn("**", text)
        self.assertIn("print(1)", text)
        self.assertNotIn("```", text)
