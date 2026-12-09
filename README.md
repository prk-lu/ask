# ask

A command-line agent harness for local LLMs, with web search, file and image input, saved chats, memory and model management built in.

## Motivation
I wanted to run AI models on my own homelab and use them from the terminal. Local models don't know anything recent, and managing them is clunky, so I built one CLI that handles chatting, tools and model management in one place.

## Features
- Chat with any local model through Ollama, and switch or download models mid-chat
- The model decides when to use tools: web search (DuckDuckGo), live weather (Open-Meteo) and a calculator
- Attach text files, PDFs and images, or pipe in output from other commands
- Chats save automatically and can be listed, resumed or deleted
- Memories and custom instructions that apply to every chat
- Thinking mode for reasoning models, speed stats, and copy-to-clipboard over SSH
- Press Esc to stop a reply mid-answer
- No API keys needed

## Commands
| Command | Description |
|---|---|
| `/s question` | Force a web search |
| `/file PATH` / `/img PATH` | Attach a file or image to your next message |
| `/think on\|off` | Let the model reason before answering |
| `/stats on\|off` | Show tokens per second after replies |
| `/copy` | Copy the last answer to your clipboard |
| `/system TEXT` / `/system reset` | Set or remove custom instructions |
| `/remember TEXT`, `/memory`, `/forget N\|all` | Manage memories |
| `/chats`, `/load N`, `/delete N\|all`, `/new` | Manage saved chats |
| `/model [NAME]` | List or switch models (downloads if needed) |
| `/ctx N`, `/ps`, `/settings` | Context length, GPU usage, all settings |

## How It Works
1. Your message is sent to the model along with descriptions of the available tools.
2. If it needs a tool, the model replies with a tool call instead of an answer.
3. The CLI runs the tool and adds the result to the conversation.
4. This repeats until the model gives a final answer.

Settings live in `~/.config/ask/config.json`. Chats and memories live in `~/.local/share/ask/`.

## Requirements
- Python
- Ollama with a tool-calling model (tested with Gemma 4 12B and Qwen3.8 27B)
- `poppler-utils` for PDFs

## Usage
```
pip install -r requirements.txt
python ask.py                       # chat
python ask.py "question"            # one question
python ask.py -s "question"         # force a search
python ask.py -f notes.pdf "..."    # ask about a file
python ask.py -c                    # continue your last chat
cat error.log | python ask.py "what's wrong?"
```

## Tests
```
python -m unittest discover -s tests -v
```
The tests run against a fake Ollama server, so no GPU or internet is needed.
