#!/usr/bin/env python3
"""ask: chat with a local Ollama model that decides when to search the web.

  ask                 start a chat  (type /s question to force a search)
  ask "question"      ask one question and exit
  ask -s "question"   ask one question, always searching first
"""
import datetime, json, os, readline, sys
import requests
from ddgs import DDGS

MODEL = os.getenv("ASK_MODEL", "gemma-plain")
URL = "http://127.0.0.1:11434/api/chat"
MAX_SEARCHES = 5  # per question, so it can't loop forever

TOOLS = [{
    "type": "function",
    "function": {
        "name": "web_search",
        "description": "Search the web for current or factual information. "
                       "Returns titles, URLs and short snippets.",
        "parameters": {
            "type": "object",
            "properties": {"query": {"type": "string", "description": "the search query"}},
            "required": ["query"],
        },
    },
}, {
    "type": "function",
    "function": {
        "name": "get_weather",
        "description": "Get the live current weather and 3-day forecast for a city.",
        "parameters": {
            "type": "object",
            "properties": {"city": {"type": "string", "description": "city name, e.g. Vancouver"}},
            "required": ["city"],
        },
    },
}]

WEATHER_CODES = {0: "clear", 1: "mostly clear", 2: "partly cloudy", 3: "overcast",
                 45: "fog", 48: "fog", 51: "light drizzle", 53: "drizzle", 55: "heavy drizzle",
                 61: "light rain", 63: "rain", 65: "heavy rain", 71: "light snow", 73: "snow",
                 75: "heavy snow", 80: "rain showers", 81: "rain showers", 82: "heavy showers",
                 95: "thunderstorm"}


def web_search(query):
    try:
        results = DDGS().text(query, max_results=5)
    except Exception as e:
        return f"Search failed: {e}"
    if not results:
        return "No results."
    return "\n\n".join(f"{r.get('title', '')}\n{r.get('href', '')}\n{r.get('body', '')}"
                       for r in results)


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


def run_tool(call):
    fn = call.get("function", {})
    name, args = fn.get("name"), fn.get("arguments") or {}
    if name == "web_search":
        print(f"\n[searching: {args.get('query', '')}]", flush=True)
        return web_search(args.get("query", ""))
    if name == "get_weather":
        print(f"\n[weather: {args.get('city', '')}]", flush=True)
        return get_weather(args.get("city", ""))
    return f"Unknown tool {name}"


def chat(messages):
    """Send the conversation to Ollama, stream the reply, return (text, tool_calls)."""
    body = {"model": MODEL, "messages": messages, "tools": TOOLS, "stream": True,
            "think": False, "options": {"num_ctx": 8192}}
    text, calls = "", []
    with requests.post(URL, json=body, stream=True, timeout=300) as r:
        if r.status_code != 200:
            sys.exit(f"Ollama error: {r.text}")
        for line in r.iter_lines():
            if not line:
                continue
            msg = json.loads(line).get("message", {})
            piece = msg.get("content", "")
            if piece:
                print(piece, end="", flush=True)
                text += piece
            calls += msg.get("tool_calls") or []
    return text, calls


def answer(messages, question, force_search=False):
    messages.append({"role": "user", "content": question})
    if force_search:  # run the search ourselves, as if the model had asked for it
        call = {"function": {"name": "web_search", "arguments": {"query": question}}}
        messages.append({"role": "assistant", "content": "", "tool_calls": [call]})
        messages.append({"role": "tool", "tool_name": "web_search", "content": run_tool(call)})
    for _ in range(MAX_SEARCHES + 1):
        try:
            text, calls = chat(messages)
        except KeyboardInterrupt:
            print("\n[stopped]")
            return
        reply = {"role": "assistant", "content": text}
        if calls:
            reply["tool_calls"] = calls
        messages.append(reply)
        if not calls:
            print()
            return
        for call in calls:
            messages.append({"role": "tool",
                             "tool_name": call.get("function", {}).get("name", ""),
                             "content": run_tool(call)})


def main():
    system = (f"Today is {datetime.date.today():%B %d, %Y}. You have a web_search tool "
              "and a get_weather tool for live weather. Use them for anything current, recent, or that you are not sure about; "
              "otherwise answer directly from your own knowledge. When you use search "
              "results, mention the source URLs. Reply in plain text only. Never use markdown: no asterisks, no pound-sign headings, "
              "no bullet symbols, no tables, no backticks. Write in short normal paragraphs.")
    messages = [{"role": "system", "content": system}]

    args = sys.argv[1:]
    if args:
        force = args[0] in ("-s", "--search")
        if force:
            args = args[1:]
        answer(messages, " ".join(args), force_search=force)
        return

    print(f"chatting with {MODEL}, web search on. /s <question> forces a search, /clear to reset, /bye or Ctrl+D to quit.")
    while True:
        try:
            q = input("\n>>> ").strip()
        except (EOFError, KeyboardInterrupt):
            print()
            break
        if not q:
            continue
        if q == "/bye":
            break
        if q == "/clear":
            messages = messages[:1]
            print("conversation cleared.")
            continue
        if q.startswith("/s "):
            answer(messages, q[3:].strip(), force_search=True)
            continue
        answer(messages, q)


if __name__ == "__main__":
    main()
