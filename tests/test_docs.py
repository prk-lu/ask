import io, os, shutil, zipfile
from unittest import mock

from helpers import AskTestCase, FakeOllama, call_tool, say
from ask import docs, storage

HERE = os.path.dirname(__file__)
W_NS = "http://schemas.openxmlformats.org/wordprocessingml/2006/main"
A_NS = "http://schemas.openxmlformats.org/drawingml/2006/main"


def make_docx(path, paragraphs):
    body = "".join(f"<w:p><w:r><w:t>{p}</w:t></w:r></w:p>" for p in paragraphs)
    with zipfile.ZipFile(path, "w") as z:
        z.writestr("word/document.xml", f'<w:document xmlns:w="{W_NS}"><w:body>{body}</w:body></w:document>')


def make_pptx(path, slides):
    with zipfile.ZipFile(path, "w") as z:
        for i, lines in enumerate(slides, 1):
            paras = "".join(f"<a:p><a:r><a:t>{line}</a:t></a:r></a:p>" for line in lines)
            z.writestr(f"ppt/slides/slide{i}.xml",
                       f'<p:sld xmlns:p="p" xmlns:a="{A_NS}"><p:cSld>{paras}</p:cSld></p:sld>')


class DocsTestCase(AskTestCase):
    def setUp(self):
        super().setUp()
        patcher = mock.patch.dict(os.environ, {"XDG_CACHE_HOME": os.path.join(self.tmp.name, "cache")})
        patcher.start()
        self.addCleanup(patcher.stop)
        self.library = os.path.join(self.tmp.name, "school")
        self.course = os.path.join(self.library, "MECH260")
        os.makedirs(os.path.join(self.course, "labs"))
        os.makedirs(os.path.join(self.library, "APSC101"))
        shutil.copy(os.path.join(HERE, "sample.pdf"), os.path.join(self.course, "rudder.pdf"))
        make_docx(os.path.join(self.course, "labs", "lab3.docx"),
                  ["Lab 3: cantilever beam deflection", "Measure the tip deflection under load."])
        make_pptx(os.path.join(self.course, "lecture5.pptx"),
                  [["Lecture 5", "Stress and strain"], ["Mohr's circle", "Principal stresses"]])
        with open(os.path.join(self.course, "notes.txt"), "w") as f:
            f.write("Bolted joints fail in shear or bearing.\n")


class TestReading(DocsTestCase):
    def test_pdf_pages(self):
        pages = docs.extract(os.path.join(self.course, "rudder.pdf"))
        self.assertEqual(pages[0][0], "p. 1")
        self.assertIn("Rudder gain is 0.8", pages[0][1])

    def test_word_document(self):
        (label, text), = docs.extract(os.path.join(self.course, "labs", "lab3.docx"))
        self.assertEqual(label, "")
        self.assertEqual(text, "Lab 3: cantilever beam deflection\nMeasure the tip deflection under load.")

    def test_slides(self):
        pages = docs.extract(os.path.join(self.course, "lecture5.pptx"))
        self.assertEqual(pages, [("slide 1", "Lecture 5\nStress and strain"),
                                 ("slide 2", "Mohr's circle\nPrincipal stresses")])

    def test_damaged_and_binary_files(self):
        bad = self.write("broken.docx", b"not a zip")
        with self.assertRaisesRegex(RuntimeError, "damaged"):
            docs.extract(bad)
        binary = self.write("data.txt", b"\0\1\2")
        with self.assertRaisesRegex(RuntimeError, "binary"):
            docs.extract(binary)

    def test_each_file_is_read_once_until_it_changes(self):
        path = os.path.join(self.course, "notes.txt")
        with mock.patch("ask.docs.extract", wraps=docs.extract) as extract:
            docs.read_pages(path)
            docs.read_pages(path)
            self.assertEqual(extract.call_count, 1)
            with open(path, "a") as f:
                f.write("Preload matters.\n")
            self.assertIn("Preload", docs.read_pages(path)[0][1])
            self.assertEqual(extract.call_count, 2)
        self.assertTrue(os.listdir(os.path.join(storage.cache_dir(), "docs")))

    def test_scan_skips_hidden_and_lock_files(self):
        for name in (".DS_Store", "~$lab3.docx", "photo.jpg"):
            open(os.path.join(self.course, name), "w").close()
        readable, other = docs.scan(self.course)
        self.assertEqual(sorted(readable), ["labs/lab3.docx", "lecture5.pptx", "notes.txt", "rudder.pdf"])
        self.assertEqual(other, ["photo.jpg"])

    def test_long_text_is_split_into_passages(self):
        text = "\n".join(f"line {i} " + "word " * 30 for i in range(100))
        passages = docs.split_text(text, size=500)
        self.assertTrue(all(len(p) <= 500 for p in passages))
        self.assertEqual(" ".join(" ".join(passages).split()), " ".join(text.split()))
        self.assertTrue(all(len(p) <= 300 for p in docs.split_text("x" * 1000, size=300)))


class TestSearch(DocsTestCase):
    def setUp(self):
        super().setUp()
        self.lib = docs.Library()
        self.lib.refresh(self.course)

    def test_best_match_first(self):
        results = self.lib.search("how do I measure beam deflection?")
        self.assertEqual(results[0].file, "labs/lab3.docx")
        self.assertEqual(self.lib.search("principal stresses")[0].where, "lecture5.pptx, slide 2")
        self.assertEqual(self.lib.search("rudder gain")[0].where, "rudder.pdf, p. 1")

    def test_no_match(self):
        self.assertEqual(self.lib.search("thermodynamics entropy"), [])
        self.assertEqual(self.lib.search("the and of"), [])  # only common words
        self.assertIn("Nothing in MECH260", docs.format_results([], "MECH260", "entropy"))

    def test_new_changed_and_removed_files(self):
        with open(os.path.join(self.course, "extra.txt"), "w") as f:
            f.write("Fatigue limit of steel.\n")
        os.remove(os.path.join(self.course, "notes.txt"))
        self.lib.refresh(self.course)
        self.assertEqual(self.lib.search("fatigue")[0].file, "extra.txt")
        self.assertEqual(self.lib.search("bolted joints"), [])

    def test_unreadable_file_is_reported_not_fatal(self):
        with open(os.path.join(self.course, "broken.pptx"), "wb") as f:
            f.write(b"garbage")
        self.lib.refresh(self.course)
        self.assertIn("broken.pptx", self.lib.problems)
        self.assertTrue(self.lib.search("mohr"))


class TestChoosingFolders(DocsTestCase):
    def test_find_folder(self):
        s = {"library": self.library, "folder": ""}
        self.assertEqual(docs.find_folder(s, "MECH260"), "MECH260")
        self.assertEqual(docs.find_folder(s, "mech"), "MECH260")      # unique start, any case
        self.assertEqual(docs.find_folder(s, "1"), "APSC101")         # number from the list
        self.assertEqual(docs.find_folder(s, "MECH260/labs"), "MECH260/labs")
        self.assertEqual(docs.find_folder(s, "all"), ".")
        self.assertEqual(docs.find_folder(s, "off"), "")
        self.assertEqual(docs.find_folder(s, self.course), "MECH260")  # full path inside the library
        elsewhere = os.path.join(self.tmp.name, "elsewhere")
        os.makedirs(elsewhere)
        self.assertEqual(docs.find_folder(s, elsewhere), elsewhere)
        with self.assertRaisesRegex(RuntimeError, "no folder called CHEM"):
            docs.find_folder(s, "CHEM")
        with self.assertRaisesRegex(RuntimeError, "/library"):
            docs.find_folder({"library": "", "folder": ""}, "MECH260")

    def test_resolve(self):
        self.assertEqual(docs.resolve({"library": self.library, "folder": "MECH260"}), self.course)
        self.assertEqual(docs.resolve({"library": self.library, "folder": "."}), self.library)
        self.assertIsNone(docs.resolve({"library": self.library, "folder": ""}))


class TestSessionWithFolder(DocsTestCase):
    def session(self, **settings):
        settings.setdefault("ctx", 2048)
        return self.make_session(library=self.library, **settings)

    def test_model_searches_the_folder(self):
        with open(os.path.join(self.course, "handbook.txt"), "w") as f:
            f.write("General safety rules for the workshop.\n" * 300)
        s = self.session()
        info = s.use_folder("MECH260")
        self.assertEqual((info["files"], info["loaded"]), (5, False))  # too big for a 2048 context
        FakeOllama.replies = [call_tool("search_docs", query="beam deflection"), say("See lab 3.")]
        s.ask("how do I do the deflection lab?")
        first, second = FakeOllama.requests
        self.assertIn("search_docs", [t["function"]["name"] for t in first["tools"]])
        self.assertIn("lab3.docx", first["messages"][0]["content"])  # files listed in the prompt
        self.assertEqual(self.ui.tools, [("searching your files", "beam deflection")])
        result = second["messages"][-1]
        self.assertEqual(result["role"], "tool")
        self.assertIn("[1] labs/lab3.docx", result["content"])

    def test_small_folder_is_attached_whole(self):
        s = self.session(ctx=32768)
        info = s.use_folder("MECH260/labs")
        self.assertTrue(info["loaded"])
        s.ask("summarize my lab")
        content = FakeOllama.requests[0]["messages"][-1]["content"]
        self.assertIn("Contents of the file lab3.docx", content)
        self.assertIn("tip deflection", content)

    def test_model_without_tools_gets_passages_in_the_question(self):
        FakeOllama.models = {"fake:latest": ["completion"]}
        s = self.session()
        s.use_folder("MECH260")
        s.ask("what is the rudder gain?")
        body = FakeOllama.requests[0]
        self.assertNotIn("tools", body)
        self.assertIn("Rudder gain is 0.8", body["messages"][-1]["content"])

    def test_no_folder_no_tool(self):
        s = self.session()
        self.assertNotIn("search_docs", [t["function"]["name"] for t in s.tool_schemas()])
        s.use_folder("MECH260")
        s.use_folder("off")
        self.assertNotIn("search_docs", [t["function"]["name"] for t in s.tool_schemas()])
        self.assertNotIn("picked their folder", s.messages[0]["content"])

    def test_folder_removed_while_in_use(self):
        s = self.session()
        s.use_folder("APSC101")
        os.rmdir(os.path.join(self.library, "APSC101"))
        self.assertIsNone(s.folder_path())
        FakeOllama.replies = [call_tool("search_docs", query="x"), say("ok")]
        s.ask("anything?")
        self.assertIn("Unknown tool", FakeOllama.requests[1]["messages"][-1]["content"])


class TestFolderCommands(DocsTestCase):
    def setUp(self):
        super().setUp()
        from ask import cli
        self.cli = cli
        patcher = mock.patch.object(cli, "OLLAMA_URL", self.ollama_url)
        patcher.start()
        self.addCleanup(patcher.stop)
        settings = storage.load_settings()
        settings.update(model="fake", stats=False)
        storage.save_settings(settings)

    def chat(self, *lines, args=()):
        with mock.patch("builtins.input", side_effect=list(lines) + ["/bye"]):
            return self.quiet(self.cli.main, list(args))[1]

    def test_library_use_and_find(self):
        out = self.chat(f"/library {self.library}", "/use mech", "/find mohr circle")
        self.assertIn("1. APSC101", out)
        self.assertIn("2. MECH260", out)
        self.assertIn("using MECH260: 4 files", out)
        self.assertIn("lecture5.pptx, slide 2", out)
        saved = storage.load_settings()
        self.assertEqual((saved["library"], saved["folder"]), (self.library, "MECH260"))
        out = self.chat("/use")  # remembered next time
        self.assertIn("searching your folder MECH260", out)
        self.assertIn("MECH260  4 files  <- in use", out)

    def test_skipped_and_unreadable_files_are_reported(self):
        open(os.path.join(self.course, "old.doc"), "w").close()
        with open(os.path.join(self.course, "broken.docx"), "wb") as f:
            f.write(b"nope")
        out = self.chat(f"/library {self.library}", "/use MECH260")
        self.assertIn("couldn't read broken.docx: the file looks damaged", out)
        self.assertIn("skipped 1 other files (.doc)", out)

    def test_bad_input(self):
        out = self.chat("/use MECH260", "/library /no/such/place", "/find beams")
        self.assertIn("set your library folder first", out)
        self.assertIn("isn't a folder", out)
        self.assertIn("no folder in use", out)

    def test_use_for_one_run_is_not_saved(self):
        storage.save_settings(dict(storage.load_settings(), library=self.library))
        FakeOllama.replies = [say("ok")]
        with mock.patch("sys.stdin", io.StringIO("")):
            self.quiet(self.cli.main, ["-u", "MECH260", "what's in lab 3?"])
        self.assertIn("lab3.docx", FakeOllama.requests[0]["messages"][0]["content"])
        self.assertEqual(storage.load_settings()["folder"], "")

    def test_missing_folder_warning(self):
        storage.save_settings(dict(storage.load_settings(), library=self.library, folder="GONE"))
        self.assertIn("the folder GONE is missing", self.chat())


class TestAttachingOfficeFiles(DocsTestCase):
    def test_file_command_reads_word_and_slides(self):
        s = self.make_session()
        s.attach_file(os.path.join(self.course, "labs", "lab3.docx"))
        s.attach_file(os.path.join(self.course, "lecture5.pptx"))
        s.ask("summarize")
        content = FakeOllama.requests[0]["messages"][-1]["content"]
        self.assertIn("tip deflection", content)
        self.assertIn("[slide 2]\nMohr's circle", content)


class TestModelKnowsWhatItCanDo(DocsTestCase):
    def test_abilities_follow_the_folder(self):
        s = self.make_session(library=self.library)
        prompt = s.messages[0]["content"]
        self.assertIn("folders named APSC101, MECH260, but none is open", prompt)
        self.assertNotIn("search_docs", prompt)
        s.use_folder("MECH260")
        s.ask("hi")
        prompt = FakeOllama.requests[-1]["messages"][0]["content"]
        self.assertIn("calculate, web_search, web_fetch, get_weather, search_docs", prompt)
        self.assertIn("folder MECH260 is open to you", prompt)
        self.assertIn("  - labs/lab3.docx", prompt)

    def test_commands_are_told_to_the_model(self):
        s = self.make_session(library=self.library)
        s.use_folder("MECH260")            # fresh chat: nothing to explain yet
        s.ask("what's in lab 3?")
        self.assertNotIn("[ask:", FakeOllama.requests[-1]["messages"][-1]["content"])
        s.use_folder("off")
        s.ask("and now?")
        last = FakeOllama.requests[-1]["messages"][-1]["content"]
        self.assertTrue(last.startswith("[ask: since your last reply, the user closed their folder MECH260"))
        self.assertTrue(last.endswith("and now?"))
        s.ask("again")                     # each note is told once
        self.assertEqual(FakeOllama.requests[-1]["messages"][-1]["content"], "again")

    def test_model_switch_is_noted(self):
        FakeOllama.models = {"fake:latest": ["completion", "tools"], "other:latest": ["completion", "tools"]}
        s = self.make_session()
        s.ask("hello")
        s.set_model("other")
        s.ask("who wrote that?")
        self.assertIn("switched models from fake to other", FakeOllama.requests[-1]["messages"][-1]["content"])
