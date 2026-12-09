import os, threading, unittest
from http.server import BaseHTTPRequestHandler, ThreadingHTTPServer
from unittest import mock

from helpers import AskTestCase
from ask import tools

ARTICLE = ("<html><head><title>Rudder Design</title><script>var x = 1;</script></head><body>"
           "<nav>Home | About | Login</nav><article><h1>Rudder design</h1>"
           "<p>A balanced rudder puts part of its area ahead of the pivot.</p>"
           "<p>This reduces the torque the servo must provide. &amp; it saves power.</p>"
           + "<p>More detail about foils and lift. </p>" * 8 +
           "</article><footer>Copyright 2026</footer></body></html>")

PAGES = {
    "/article": ("text/html; charset=utf-8", ARTICLE.encode()),
    "/plain": ("text/plain", b"just some text"),
    "/blob": ("application/octet-stream", b"\0\1\2"),
    "/empty": ("text/html", b"<html><body><script>render()</script></body></html>"),
}


class SiteHandler(BaseHTTPRequestHandler):
    def do_GET(self):
        if self.path == "/moved":
            self.send_response(302)
            self.send_header("Location", "/article")
            self.send_header("Content-Length", "0")
            self.end_headers()
            return
        if self.path == "/doc.pdf":
            with open(os.path.join(os.path.dirname(__file__), "sample.pdf"), "rb") as f:
                page = ("application/pdf", f.read())
        else:
            page = PAGES.get(self.path)
        if not page:
            self.send_response(404)
            self.send_header("Content-Length", "0")
            self.end_headers()
            return
        self.send_response(200)
        self.send_header("Content-Type", page[0])
        self.send_header("Content-Length", str(len(page[1])))
        self.end_headers()
        self.wfile.write(page[1])

    def log_message(self, *args):
        pass


class TestCalculator(unittest.TestCase):
    def test_arithmetic(self):
        self.assertEqual(tools.calculate("23*47"), "23*47 = 1081")
        self.assertEqual(tools.calculate("(3+4)**2/7"), "(3+4)**2/7 = 7")
        self.assertEqual(tools.calculate("2^10"), "2^10 = 1024")

    def test_functions_and_constants(self):
        self.assertEqual(tools.calculate("sqrt(2)*pi"), "sqrt(2)*pi = 4.44288293816")
        self.assertEqual(tools.calculate("factorial(10)"), "factorial(10) = 3628800")

    def test_refuses_code(self):
        for bad in ("__import__('os').system('ls')", "open('/etc/passwd')", "(1).__class__",
                    "[x for x in range(9)]", "lambda: 1", "'a' * 5"):
            self.assertTrue(tools.calculate(bad).startswith("Could not calculate"), bad)

    def test_refuses_huge_numbers(self):
        self.assertIn("too large", tools.calculate("9**9**9"))
        self.assertIn("too large", tools.calculate("factorial(100000)"))

    def test_errors_are_reported(self):
        self.assertIn("division by zero", tools.calculate("1/0"))


class TestRegistry(unittest.TestCase):
    def test_every_tool_has_a_schema(self):
        names = {s["function"]["name"] for s in tools.schemas()}
        self.assertEqual(names, {"calculate", "web_search", "web_fetch", "get_weather"})
        fetch = tools.REGISTRY["web_fetch"].schema()["function"]
        self.assertEqual(fetch["parameters"]["required"], ["url"])


class TestWebFetch(AskTestCase):
    @classmethod
    def setUpClass(cls):
        super().setUpClass()
        cls.site = ThreadingHTTPServer(("127.0.0.1", 0), SiteHandler)
        threading.Thread(target=cls.site.serve_forever, daemon=True).start()
        cls.base = f"http://127.0.0.1:{cls.site.server_port}"

    @classmethod
    def tearDownClass(cls):
        cls.site.shutdown()
        super().tearDownClass()

    def fetch(self, path):
        with mock.patch.object(tools, "ALLOW_PRIVATE", True):
            return tools.web_fetch(self.base + path)

    def test_reads_article_text_without_clutter(self):
        text = self.fetch("/article")
        self.assertTrue(text.startswith("Rudder Design\n"))
        self.assertIn("balanced rudder puts part of its area", text)
        self.assertIn("& it saves power", text)
        for clutter in ("var x", "Login", "Copyright"):
            self.assertNotIn(clutter, text)

    def test_follows_redirects(self):
        text = self.fetch("/moved")
        self.assertIn(self.base + "/article", text)
        self.assertIn("balanced rudder", text)

    def test_plain_text_and_pdf(self):
        self.assertIn("just some text", self.fetch("/plain"))
        if __import__("shutil").which("pdftotext"):
            self.assertIn("Rudder gain is 0.8", self.fetch("/doc.pdf"))

    def test_unreadable_pages(self):
        self.assertIn("can't read this kind of file", self.fetch("/blob"))
        self.assertIn("error 404", self.fetch("/missing"))
        self.assertIn("no readable text", self.fetch("/empty"))

    def test_private_addresses_are_blocked(self):
        for url in (self.base + "/article", "http://192.168.1.1/", "http://100.64.180.14:8096/",
                    "http://localhost:11434/api/tags", "http://169.254.169.254/latest/meta-data"):
            self.assertIn("private network", tools.web_fetch(url), url)

    def test_only_web_links(self):
        self.assertIn("only http and https", tools.web_fetch("file:///etc/passwd"))

    def test_public_address_check(self):
        self.assertTrue(tools.is_public("8.8.8.8"))
        self.assertFalse(tools.is_public("10.0.0.5"))


class TestWeather(unittest.TestCase):
    def test_formatting(self):
        geo = {"results": [{"name": "Vancouver", "admin1": "BC", "country": "Canada",
                            "latitude": 49.2, "longitude": -123.1}]}
        forecast = {"current": {"time": "now", "temperature_2m": 6, "apparent_temperature": 3,
                                "weather_code": 61, "wind_speed_10m": 14, "precipitation": 0.4},
                    "daily": {"time": ["d1"], "temperature_2m_min": [2], "temperature_2m_max": [7],
                              "precipitation_probability_max": [90], "weather_code": [63]}}
        replies = iter([geo, forecast])
        fake_get = mock.Mock(side_effect=lambda *a, **k: mock.Mock(json=lambda: next(replies)))
        with mock.patch("ask.tools.requests.get", fake_get):
            text = tools.get_weather("Vancouver")
        self.assertIn("Vancouver, BC, Canada", text)
        self.assertIn("6C, feels like 3C, light rain", text)
        self.assertIn("d1: 2 to 7C, rain, 90% chance", text)


if __name__ == "__main__":
    unittest.main()
