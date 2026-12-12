# ask

A command-line agent harness for local LLMs, with web search, page reading, search over your own documents, file and image input, saved chats, memory and automatic context management.

## Motivation
I wanted to run AI models on my own homelab and use them from the terminal. Local models don't know anything recent, and managing them is clunky, so I built one CLI that handles chatting, tools and model management in one place.

## Features
- Chat with any local model through Ollama, and switch or download models mid-chat
- Also use other local model programs with an OpenAI-compatible API (Strata, llama.cpp, LM Studio, vLLM). ask starts and stops them so they take turns on the GPU with Ollama
- The model decides when to use tools: web search, reading full web pages, live weather and a calculator
- Point it at a folder of PDFs, Word files and slides: the model searches them and says which file and page it used
- Attach text, PDF, Word and PowerPoint files or images, or pipe in output from other commands
- Long chats are summarized automatically so they never overflow the context window
- Chats save automatically and can be listed, resumed or deleted
- Memories and custom instructions that apply to every chat
- One `/think` command for reasoning models: on/off, or off to extra on models with levels. Plus speed stats and copy-to-clipboard over SSH
- Replies are drawn as formatted markdown (headings, lists, tables, highlighted code) with math turned into readable Unicode, e.g. `\frac{PL^3}{3EI}` becomes (P L³)/(3 E I). `/format plain` switches back to simple text
- Press Esc to stop a reply mid-answer
- No API keys needed

## Commands
| Command | Description |
|---|---|
| `/search question` (or `/s`) | Search the web first, then answer |
| `/file PATH` / `/img PATH` | Attach a file or image to your next message |
| `/library PATH` | Set the folder that holds your folders of documents |
| `/use FOLDER\|all\|off` | Let the model search one of those folders |
| `/find WORDS` | Search the folder yourself and see the best matches |
| `/think [LEVEL]` | How much the model thinks first: `on\|off`, or `off` to `extra` on models with levels (like Qwen4) |
| `/format rich\|plain` | Formatted markdown and math, or plain text |
| `/context` / `/compact` | See how full the context is, or summarize now |
| `/remember TEXT`, `/memory`, `/forget N\|all` | Manage memories |
| `/system TEXT` / `/system reset` | Set or remove custom instructions |
| `/chats`, `/load N`, `/delete N\|all`, `/new` | Manage saved chats |
| `/clear` | Clear the screen (the chat carries on) |
| `/model [NAME]`, `/vision [NAME]` | List or switch models |
| `/engine add NAME URL --start "..." --stop "..."` | Add another model server; also `/engine start\|stop\|remove NAME` |
| `/ctx N`, `/ps`, `/stats`, `/copy`, `/settings` | Context length, GPU usage, speed, clipboard, settings |

Run `/help` for the full list.

## How It Works
1. Your message is sent to the model along with descriptions of the available tools.
2. If it needs a tool, the model replies with a tool call instead of an answer.
3. The CLI runs the tool and adds the result to the conversation.
4. This repeats until the model gives a final answer.

Before each message, ask rebuilds the model's instructions from the current state: which tools it has right now, whether a folder of your files is open, how attachments reach it and which commands you can use. When you change something mid-chat (open or close a folder, switch models, change formatting or memories), a short note is added to your next message, so the model never gets confused about what it can do.

Before each request, the conversation size is estimated. If it's close to the context limit, older exchanges are summarized by the model into a short note, while the most recent exchanges are kept word for word.

For documents, text is pulled out of each PDF, Word file and slide deck once and cached, then split into short passages. When the model calls `search_docs`, passages are ranked by keyword relevance (BM25) and the best few are returned with their file name and page. A folder small enough to fit in the context is also attached whole. No embedding model or vector database is needed.

Besides Ollama, ask can use other programs on the same machine that run models, called engines here (for example Strata). Their models are named `MODEL@ENGINE`, such as `qwen4-35b-a3b-compact@strata`. When you switch to one, ask unloads Ollama's model to free the GPU, runs the engine's start command and waits until it's ready. Switching back runs its stop command. Engines speak the OpenAI-style message format (a common layout for requests, not OpenAI's servers), so ask converts messages to that layout and back. Everything stays on your computer, and tools, document search and saved chats work the same on either.

`web_fetch` only opens public addresses, so a web page can't trick the model into reading your router, server or other devices on your network.

## Project layout
| File | Role |
|---|---|
| `ask/session.py` | The agent: conversation, tool loop, context management |
| `ask/tools.py` | Tools, registered with a `@tool` decorator |
| `ask/backend.py` | Model servers: Ollama, OpenAI-compatible engines, and the router that swaps them |
| `ask/context.py` | Token estimates and summarizing |
| `ask/storage.py` | Settings, memories and chats on disk |
| `ask/docs.py` | Reading and searching your folders of documents |
| `ask/attachments.py` | Reading files and images |
| `ask/render.py` | Drawing markdown and math in the terminal |
| `ask/cli.py` | Terminal interface and commands |

The session reports events (tokens, tool calls, notices) to a UI object instead of printing, so the same core could drive a chat bot or web page.

## Requirements
- Python 3.10+
- Ollama with a tool-calling model (tested with Gemma 4 12B and Qwen3.8 27B), and optionally an OpenAI-compatible server such as Strata (tested with Qwen4-35B-A3B)
- `poppler-utils` for PDFs

## Install and use
```
pip install -e .
ask                       # chat
ask "question"            # one question
ask -s "question"         # search the web first
ask -t high "question"    # think harder this time
ask -f notes.pdf "..."    # ask about a file
ask -u MECH260 "..."      # ask about a folder of your files
ask -c                    # continue your last chat
cat error.log | ask "what's wrong?"
```
Settings live in `~/.config/ask/`, chats and memories in `~/.local/share/ask/`, and text read from your documents in `~/.cache/ask/`.

## Tests
```
python -m unittest discover -s tests -v
```
The tests run against a fake Ollama server and a local test website, so no GPU or internet is needed.
