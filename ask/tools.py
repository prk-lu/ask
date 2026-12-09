"""Tools the model can call. To add one, write a function and decorate it with @tool:
the schema Ollama needs is built from the decorator, so there's one place to edit."""
import ast, html.parser, ipaddress, math, operator, os, socket, subprocess, tempfile, urllib.parse
from dataclasses import dataclass

import requests
from ddgs import DDGS

REGISTRY = {}


@dataclass
class Tool:
    name: str
    label: str          # shown while it runs, e.g. [searching: ...]
    description: str    # tells the model when to use it
    params: dict        # parameter name -> description (all strings)
    func: callable

    def schema(self):
        return {"type": "function", "function": {
            "name": self.name, "description": self.description,
            "parameters": {"type": "object", "required": list(self.params),
                           "properties": {p: {"type": "string", "description": d}
                                          for p, d in self.params.items()}}}}


def tool(label, description, **params):
    def register(func):
        REGISTRY[func.__name__] = Tool(func.__name__, label, description, params, func)
        return func
    return register


def schemas():
    return [t.schema() for t in REGISTRY.values()]


# ---------- calculate ----------

_OPS = {ast.Add: operator.add, ast.Sub: operator.sub, ast.Mult: operator.mul,
        ast.Div: operator.truediv, ast.FloorDiv: operator.floordiv, ast.Mod: operator.mod,
        ast.Pow: operator.pow, ast.USub: operator.neg, ast.UAdd: operator.pos}
_FUNCS = {n: getattr(math, n) for n in (
    "sqrt", "sin", "cos", "tan", "asin", "acos", "atan", "atan2", "sinh", "cosh", "tanh",
    "log", "log10", "log2", "exp", "floor", "ceil", "radians", "degrees", "hypot", "factorial")}
_FUNCS.update(abs=abs, round=round, min=min, max=max)
_CONSTS = {"pi": math.pi, "e": math.e, "tau": math.tau}


def _calc(node):
    """Evaluate a parsed expression, allowing only numbers, math operators and math functions."""
    if isinstance(node, ast.Constant) and type(node.value) in (int, float):
        return node.value
    if isinstance(node, ast.Name) and node.id in _CONSTS:
        return _CONSTS[node.id]
    if isinstance(node, ast.UnaryOp) and type(node.op) in _OPS:
        return _OPS[type(node.op)](_calc(node.operand))
    if isinstance(node, ast.BinOp) and type(node.op) in _OPS:
        left, right = _calc(node.left), _calc(node.right)
        if isinstance(node.op, ast.Pow) and left not in (0, 1, -1) and right > 0 \
                and math.log10(abs(left)) * right > 10_000:
            raise ValueError("result would be too large")
        return _OPS[type(node.op)](left, right)
    if isinstance(node, ast.Call) and isinstance(node.func, ast.Name) \
            and node.func.id in _FUNCS and not node.keywords:
        args = [_calc(a) for a in node.args]
        if node.func.id == "factorial" and args and args[0] > 2000:
            raise ValueError("factorial input too large")
        return _FUNCS[node.func.id](*args)
    raise ValueError("only numbers, + - * / ** % //, parentheses, pi, e and math functions are allowed")


@tool("calculating", "Evaluate a math expression exactly, e.g. 23*47, (3+4)**2/7 or "
      "sqrt(2)*pi. Use this for any arithmetic instead of working it out yourself.",
      expression="the expression to evaluate")
def calculate(expression):
    expr = expression.replace("^", "**").replace("×", "*").replace("÷", "/")
    try:
        result = _calc(ast.parse(expr, mode="eval").body)
    except (SyntaxError, ValueError, TypeError, ZeroDivisionError, OverflowError) as e:
        return f"Could not calculate {expression}: {e}"
    if isinstance(result, float):
        result = f"{result:.12g}"
    return f"{expression} = {result}"


# ---------- web_search ----------

@tool("searching", "Search the web for current or factual information. Returns titles, "
      "URLs and short snippets. Use web_fetch on a result to read the full page.",
      query="the search query")
def web_search(query):
    try:
        results = DDGS().text(query, max_results=5)
    except Exception as e:
        return f"Search failed: {e}"
    if not results:
        return "No results."
    return "\n\n".join(f"{r.get('title', '')}\n{r.get('href', '')}\n{r.get('body', '')}"
                       for r in results)


# ---------- web_fetch ----------

class FetchError(Exception):
    pass


ALLOW_PRIVATE = False  # the tests switch this on to fetch from a local test server
_TAILSCALE = ipaddress.ip_network("100.64.0.0/10")
_HEADERS = {"User-Agent": "Mozilla/5.0 (X11; Linux x86_64) ask-cli",
            "Accept": "text/html,application/xhtml+xml,text/plain,application/pdf;q=0.9,*/*;q=0.5"}
MAX_DOWNLOAD = 5_000_000


def is_public(host):
    """True only if every address the host points to is on the public internet.
    Stops a web page from tricking the model into reading your router, server or tailnet."""
    try:
        infos = socket.getaddrinfo(host, None)
    except socket.gaierror:
        raise FetchError(f"couldn't find the website {host}")
    for info in infos:
        ip = ipaddress.ip_address(info[4][0])
        if ip.is_private or ip.is_loopback or ip.is_link_local or ip.is_reserved \
                or ip.is_multicast or ip.is_unspecified or ip in _TAILSCALE:
            return False
    return True


def download(url):
    """GET a page, checking every redirect too. Returns (final_url, content_type, bytes, encoding)."""
    for _ in range(6):
        parts = urllib.parse.urlsplit(url)
        if parts.scheme not in ("http", "https") or not parts.hostname:
            raise FetchError("only http and https links can be opened")
        if not ALLOW_PRIVATE and not is_public(parts.hostname):
            raise FetchError("that address is on a private network, so it's blocked")
        with requests.get(url, headers=_HEADERS, timeout=20, stream=True, allow_redirects=False) as r:
            if r.is_redirect:
                url = urllib.parse.urljoin(url, r.headers.get("location", ""))
                continue
            if r.status_code >= 400:
                raise FetchError(f"the site answered with error {r.status_code}")
            body = r.raw.read(MAX_DOWNLOAD, decode_content=True)
            return url, r.headers.get("content-type", "").lower(), body, r.encoding
    raise FetchError("too many redirects")


class _PageText(html.parser.HTMLParser):
    """Pulls readable text out of HTML, skipping scripts, menus and other clutter."""
    CLUTTER = {"script", "style", "noscript", "svg", "template", "iframe", "button", "form"}
    LAYOUT = {"nav", "header", "footer", "aside"}
    BLOCKS = {"p", "div", "li", "tr", "br", "pre", "blockquote", "section", "article", "table",
              "dd", "dt", "figcaption", "h1", "h2", "h3", "h4", "h5", "h6", "main"}

    def __init__(self, skip_layout):
        super().__init__(convert_charrefs=True)
        self.skip_tags = self.CLUTTER | (self.LAYOUT if skip_layout else set())
        self.depth, self.parts, self.title, self.in_title = 0, [], "", False

    def handle_starttag(self, tag, attrs):
        if tag in self.skip_tags:
            self.depth += 1
        elif tag == "title":
            self.in_title = True
        elif tag in self.BLOCKS:
            self.parts.append("\n")

    def handle_endtag(self, tag):
        if tag in self.skip_tags:
            self.depth = max(0, self.depth - 1)
        elif tag == "title":
            self.in_title = False
        elif tag in self.BLOCKS:
            self.parts.append("\n")

    def handle_startendtag(self, tag, attrs):
        if tag in self.BLOCKS:
            self.parts.append("\n")

    def handle_data(self, data):
        if self.in_title:
            self.title += data
        elif not self.depth:
            self.parts.append(data)

    def text(self):
        lines = (" ".join(line.split()) for line in "".join(self.parts).splitlines())
        return "\n".join(line for line in lines if line)


def html_to_text(page):
    """Returns (title, text). Retries without dropping menus if that left too little."""
    for skip_layout in (True, False):
        p = _PageText(skip_layout)
        p.feed(page)
        p.close()
        if len(p.text()) >= 200 or not skip_layout:
            return " ".join(p.title.split()), p.text()


def pdf_to_text(data):
    with tempfile.NamedTemporaryFile(suffix=".pdf") as f:
        f.write(data)
        f.flush()
        try:
            return subprocess.run(["pdftotext", "-layout", f.name, "-"], capture_output=True,
                                  text=True, check=True).stdout
        except FileNotFoundError:
            raise FetchError("reading PDFs needs pdftotext: sudo apt install poppler-utils")
        except subprocess.CalledProcessError:
            raise FetchError("couldn't read that PDF")


@tool("reading", "Open a web page or PDF link and read its full text. Use it after web_search "
      "when a snippet isn't enough, or when the user gives you a link.",
      url="the full http or https address")
def web_fetch(url):
    try:
        final, ctype, body, encoding = download(url.strip())
        if "pdf" in ctype or final.lower().endswith(".pdf"):
            title, text = "", pdf_to_text(body)
        elif "html" in ctype or body.lstrip()[:15].lower().startswith((b"<!doctype", b"<html")):
            title, text = html_to_text(body.decode(encoding or "utf-8", errors="replace"))
        elif ctype.startswith("text/") or "json" in ctype or "xml" in ctype:
            title, text = "", body.decode(encoding or "utf-8", errors="replace")
        else:
            raise FetchError(f"can't read this kind of file ({ctype or 'unknown type'})")
    except FetchError as e:
        return f"Could not open {url}: {e}"
    except requests.RequestException as e:
        return f"Could not open {url}: {e.__class__.__name__}"
    if not text.strip():
        return f"{final} loaded but had no readable text (it may need JavaScript)."
    return f"{title}\n{final}\n\n{text}" if title else f"{final}\n\n{text}"


# ---------- get_weather ----------

WEATHER_CODES = {0: "clear", 1: "mostly clear", 2: "partly cloudy", 3: "overcast",
                 45: "fog", 48: "fog", 51: "light drizzle", 53: "drizzle", 55: "heavy drizzle",
                 61: "light rain", 63: "rain", 65: "heavy rain", 71: "light snow", 73: "snow",
                 75: "heavy snow", 80: "rain showers", 81: "rain showers", 82: "heavy showers",
                 95: "thunderstorm"}


@tool("weather", "Get the live current weather and 3-day forecast for a city.",
      city="city name, e.g. Vancouver")
def get_weather(city):
    """Live weather from Open-Meteo (free, no key)."""
    try:
        geo = requests.get("https://geocoding-api.open-meteo.com/v1/search",
                           params={"name": city, "count": 1}, timeout=15).json()
        if not geo.get("results"):
            return f"Could not find a city called {city}."
        place = geo["results"][0]
        w = requests.get("https://api.open-meteo.com/v1/forecast", params={
            "latitude": place["latitude"], "longitude": place["longitude"],
            "current": "temperature_2m,apparent_temperature,weather_code,wind_speed_10m,precipitation",
            "daily": "temperature_2m_max,temperature_2m_min,precipitation_probability_max,weather_code",
            "timezone": "auto", "forecast_days": 3}, timeout=15).json()
    except Exception as e:
        return f"Weather lookup failed: {e}"
    c, d = w["current"], w["daily"]
    lines = [f"{place['name']}, {place.get('admin1', '')}, {place.get('country', '')}",
             f"Now ({c['time']}): {c['temperature_2m']}C, feels like {c['apparent_temperature']}C, "
             f"{WEATHER_CODES.get(c['weather_code'], 'code ' + str(c['weather_code']))}, "
             f"wind {c['wind_speed_10m']} km/h, precipitation {c['precipitation']} mm"]
    for i, day in enumerate(d["time"]):
        lines.append(f"{day}: {d['temperature_2m_min'][i]} to {d['temperature_2m_max'][i]}C, "
                     f"{WEATHER_CODES.get(d['weather_code'][i], 'code ' + str(d['weather_code'][i]))}, "
                     f"{d['precipitation_probability_max'][i]}% chance of precipitation")
    return "\n".join(lines)
