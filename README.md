# ask

A terminal chat tool for local LLMs, with web search, search over your own documents, and saved chats.

## Features
- Works with Ollama, and with other local engines like Strata or llama.cpp. ask swaps them on the GPU for you
- The model searches the web, reads pages, checks the weather and does math when it needs to
- Point it at a folder of PDFs, Word files and slides, and it answers with the file and page it used
- Formatted replies with readable math, saved chats, memories, and Esc to stop a reply
- Everything runs on your own computer. No API keys needed

## Commands
| Command | What it does |
|---|---|
| `/search QUESTION` | Search the web first |
| `/use FOLDER` | Let the model search a folder of your files |
| `/file PATH`, `/img PATH` | Attach a file or image |
| `/model [NAME]` | List or switch models |
| `/think [LEVEL]` | How much the model thinks first |
| `/chats`, `/load N`, `/new` | Saved chats |
| `/remember TEXT` | Save a memory for every chat |

Run `/help` for everything else.

## Install
Needs Python 3.10+, Ollama and `poppler-utils`.
```
pip install -e .
ask                     # chat
ask "question"          # one question
ask -u MECH260 "..."    # ask about a folder of your files
```

## Tests
```
python -m unittest discover -s tests
```
Runs against fake servers, so no GPU or internet is needed.
