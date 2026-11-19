# Overruled, Eventually: the agent

An open-source AI agent that takes a legal question in plain words, finds similar U.S. Supreme Court dissents (1955–2020), and shows which ones a later majority came around to.

- **Model:** any open-source instruct model, running locally with [Ollama](https://ollama.com) (default `qwen2.5:7b`). Free, no API key, works offline.
- **Agent:** a [LangGraph](https://github.com/langchain-ai/langgraph) graph: `read_case → search → check_vindication → explain`
- **Data:** every case, number and quote comes from our dataset (`data/`), never from the model

## Run it

```bash
# 1. Install Ollama (https://ollama.com/download) and get a model (one time, ~4.7 GB)
ollama pull qwen2.5:7b

# 2. Python packages (from the project folder)
.venv/bin/pip install -r agent/requirements.txt

# 3. Start the app
cd agent
../.venv/bin/uvicorn server:app --port 8000
```

Open **http://localhost:8000** and describe a case.

Try it from the terminal without the page:
```bash
cd agent && ../.venv/bin/python graph.py "Can the police search my phone without a warrant?"
```

### Settings
| Variable | Default | |
|---|---|---|
| `OLLAMA_MODEL` | `qwen2.5:7b` | Any Ollama instruct model, e.g. `llama3.1:8b` |
| `OLLAMA_URL` | `http://localhost:11434` | Where Ollama is running |

## Data it needs
`data/search_index.json` and `data/explorer_data.json`, built by the data pipeline:
```bash
.venv/bin/python step3_vindication.py
.venv/bin/python export_explorer.py
.venv/bin/python export_search_index.py
```

## How it works
| Step | What | Uses the model? |
|---|---|---|
| `read_case` | Turns the description into the legal terms courts use | Yes (JSON output) |
| `search` | TF-IDF match against 6,366 dissents | No (`data_tools.search_dissents`) |
| `check_vindication` | How many similar dissents a later majority cited, and how long it took | No (`data_tools.vindication_stats`) |
| `explain` | A 3-sentence plain-language summary, from the facts only | Yes |

If Ollama isn't running, the agent still works: it matches the user's own words (plus a small everyday-to-legal word list) and writes the summary from the numbers.

The page (`web/index.html`) also works on its own as a static site (e.g. GitHub Pages) with the two data files next to it; without the server it falls back to searching in the browser.

## Files
- `graph.py`: the LangGraph agent and the Ollama calls
- `data_tools.py`: search and vindication stats (the agent's tools)
- `server.py`: FastAPI: `POST /api/ask`, `GET /api/health`, serves the page
- `web/index.html`: the Dissent Explorer (Explore / Will it win? / Time machine)

## Next
- Add tools: `get_transcript`, `judge_profile`, `predict_dissent` (from oral argument)
- Turn the fixed graph into a tool-calling loop so the model chooses which tools to run
- Extend data to 2025 (CourtListener / supremecourt.gov)
