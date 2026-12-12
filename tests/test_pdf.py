import os
from unittest import mock

from helpers import AskTestCase, FakeOllama, call_tool, say
from ask import pdf, storage
from ask.pdf import UnknownLatex, latex_to_typst, markdown_to_typst


class TestMath(AskTestCase):
    def test_latex_becomes_typst(self):
        cases = {
            r"\frac{P L^3}{3 E I}": "frac(P L^(3), 3 E I)",
            r"\sigma_{max}": 'σ_("max")',          # a word in a subscript stays a word
            r"mc^2": "m c^(2)",                       # letters side by side multiply
            r"\sqrt[3]{x}": "root(3, x)",
            r"\sin\theta": "sin θ",
            r"F/A": r"F \/ A",                         # a slash, not a stacked fraction
            r"\text{for all } x": '"for all " x',
        }
        for latex, expected in cases.items():
            self.assertEqual(latex_to_typst(latex), expected, latex)

    def test_unknown_latex_falls_back_to_text(self):
        with self.assertRaises(UnknownLatex):
            latex_to_typst(r"\begin{pmatrix} a \end{pmatrix}")
        self.assertTrue(pdf.math(r"\weirdcommand x", False).startswith('$"'))


class TestDocuments(AskTestCase):
    def folder(self):
        return os.path.join(self.tmp.name, "out")

    def test_awkward_text_still_typesets(self):
        md = ("# Notes\n\nPrice $5 or $10, email a@b.com, path C:\\temp\\x, http://x.com/a_b?q=1#top, "
              "#hashtag, <tag>, 50% off, a*b*c, ~home, // not a comment, /* nor this */, "
              "**bold**(in brackets) and `code with \"quotes\"` and [a link](https://example.com).\n\n"
              "= not a heading\n\n- [ ] task\n- item with $x_1$\n\n2026. A year, not a list.\n")
        path, pages = pdf.make_pdf("Awkward", md, self.folder())
        self.assertTrue(os.path.getsize(path) > 1000)
        self.assertEqual(pages, 1)

    def test_everything_markdown_can_do(self):
        md = open(os.path.join(os.path.dirname(__file__), "sample.md")).read() if False else (
            "## Heading\n\nText with **bold**, *italic*, ~~gone~~ and $E = mc^2$.\n\n$$\\int_0^1 x^2 dx$$\n\n"
            "1. one\n2. two\n   - nested\n\n> a quote\n\n| A | B |\n|:--|--:|\n| 1 | 2 |\n| 3 |\n\n"
            "```python\nprint('hi')\n```\n\n---\n\nThe end.")
        path, _ = pdf.make_pdf("Everything", md, self.folder(), "test-model")
        self.assertTrue(path.endswith("everything.pdf"))

    def test_number_at_the_start_is_not_a_list(self):
        self.assertEqual(markdown_to_typst("2026\\. A year."), "2026\\. A year.")

    def test_names_dont_overwrite(self):
        first, _ = pdf.make_pdf("Cheat Sheet!", "hi", self.folder())
        second, _ = pdf.make_pdf("Cheat Sheet!", "hi", self.folder())
        self.assertEqual(os.path.basename(first), "cheat-sheet.pdf")
        self.assertEqual(os.path.basename(second), "cheat-sheet-2.pdf")

    def test_repeated_title_is_dropped(self):
        self.assertNotIn("Cheat", markdown_to_typst(pdf._strip_title("Cheat Sheet", "# Cheat Sheet\n\nBody")))

    def test_bad_equations_dont_stop_the_pdf(self):
        with mock.patch.object(pdf, "math", return_value="$ frac( $"):  # broken Typst on purpose
            path, _ = pdf.make_pdf("Fallback", "Stress is $\\sigma = F/A$.", self.folder())
        self.assertTrue(os.path.exists(path))


class TestModelMakesPdfs(AskTestCase):
    def test_tool_saves_into_the_library(self):
        library = os.path.join(self.tmp.name, "school")
        os.makedirs(library)
        s = self.make_session(library=library)
        self.assertIn("create_pdf makes a typeset PDF", s.messages[0]["content"])
        FakeOllama.replies = [call_tool("create_pdf", title="Beam Notes", content="## Deflection\n\n$\\delta = \\frac{PL^3}{3EI}$"),
                              say("Made it.")]
        s.ask("make me a pdf about beams")
        result = FakeOllama.requests[1]["messages"][-1]["content"]
        self.assertIn(os.path.join(library, "outputs", "beam-notes.pdf"), result)
        self.assertTrue(os.path.exists(os.path.join(library, "outputs", "beam-notes.pdf")))
        self.assertEqual(self.ui.tools, [("making a PDF", "Beam Notes")])

    def test_files_command(self):
        from ask import cli
        out_dir = os.path.join(self.tmp.name, "made")
        storage.save_settings(dict(storage.load_settings(), model="fake", outputs=out_dir))
        pdf.make_pdf("Lab Report", "hi", out_dir)
        with mock.patch.object(cli, "OLLAMA_URL", self.ollama_url), \
                mock.patch("builtins.input", side_effect=["/files", "/bye"]):
            out = self.quiet(cli.main, [])[1]
        self.assertIn(f"made files go to {out_dir}", out)
        self.assertIn("lab-report.pdf", out)


class TestStyles(AskTestCase):
    def test_both_styles_typeset(self):
        md = "## Part\n\n| A | B |\n|---|---|\n| 1 | 2 |\n\n$x^2$ and [link](https://example.com)"
        for style in ("minimal", "classic"):
            path, _ = pdf.make_pdf(f"Style {style}", md, os.path.join(self.tmp.name, "out"), style=style)
            self.assertTrue(os.path.getsize(path) > 1000, style)
        self.assertIn("stroke: 0.5pt + black", markdown_to_typst("| A |\n|---|\n| 1 |", grid=True))
        self.assertIn('"Calibri"', pdf.document("T", "x", style="minimal"))
        self.assertNotIn("Made with ask", pdf.document("T", "x", style="minimal"))
        self.assertIn("Made with ask", pdf.document("T", "x", style="classic"))

    def test_pdf_command(self):
        from ask import cli
        storage.save_settings(dict(storage.load_settings(), model="fake"))
        with mock.patch.object(cli, "OLLAMA_URL", self.ollama_url), \
                mock.patch("builtins.input", side_effect=["/pdf", "/pdf classic", "/bye"]):
            out = self.quiet(cli.main, [])[1]
        self.assertIn("PDF style is minimal", out)
        self.assertIn("PDFs will use the classic style", out)
        self.assertEqual(storage.load_settings()["pdf_style"], "classic")
