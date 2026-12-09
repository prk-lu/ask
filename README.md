# ask

A command-line interface for local LLMs, with web search, model switching and GPU monitoring built in.

## Motivation
I wanted to run AI models on my own homelab and use them from the terminal. Local models don't know anything recent, and managing them is clunky, so I built one CLI that handles chatting, web search and model management in one place.

## Features
- Chat with any local model through Ollama
- Switch models mid-chat, or download new ones (including Hugging Face GGUFs)
- Model decides when to search the web (DuckDuckGo) or check live weather (Open-Meteo)
- Check if the model fits on the GPU and adjust context length
- Remembers your model and settings between runs
- No API keys needed

## Commands
| Command | Description |
|---|---|
| `/model` | List downloaded models |
| `/model NAME` | Switch model (downloads if needed) |
| `/s question` | Force a web search |
| `/ctx N` | Set context length |
| `/ps` | Show loaded model and GPU usage |
| `/clear` | Reset the conversation |
| `/help` | Show all commands |
| `/bye` | Quit |

## How It Works
1. Your question is sent to the model along with the available tools.
2. If it needs current info, the model asks to use a tool.
3. The CLI runs the search and gives the results back.
4. The model answers using the results.

## Requirements
- Python
- Ollama with a tool-calling model (tested with Gemma 4 12B)

## Usage
```
pip install -r requirements.txt
python ask.py                      # chat
python ask.py "question"           # one question
python ask.py -s "question"        # force a search
python ask.py -m gemma4:12b "..."  # use a specific model
```
