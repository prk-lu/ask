# ask

Terminal chat for a local LLM that can search the web and check live weather.

## Motivation
I wanted to run an AI model on my own homelab. Local models don't know anything recent, so I built a tool that lets the model search the web when it needs to.

## Features
- Chat with a local model through Ollama
- Model decides when to search the web (DuckDuckGo)
- Live weather (Open-Meteo)
- Force a search with `-s` or `/s`
- No API keys needed

## How It Works
1. Your question is sent to the model along with the available tools.
2. If it needs current info, the model asks to use a tool.
3. The script runs the search and gives the results back.
4. The model answers using the results.

## Requirements
- Python
- Ollama with a tool-calling model (tested with Gemma 4 12B)

## Usage
```
pip install -r requirements.txt
python ask.py                # chat
python ask.py "question"     # one question
python ask.py -s "question"  # force a search
```
