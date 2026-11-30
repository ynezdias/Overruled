# The agent and website

A LangGraph agent, FastAPI server and website. It finds dissents (1955-2020) like your question and
shows how later majorities treated them. **To run it and for the full setup, see the
[main README](../../README.md).** From the main folder, the short version is:
`python3 start_app.py` (Windows: `py start_app.py`).

## How it works
`read_case -> search -> check_treatment -> check_vindication -> explain`

| Step | What it does | Uses live AI? |
|---|---|---|
| `read_case` | Turns the question into legal search terms | Yes (if it's off, matches words) |
| `search` | Compares key terms with 6,366 dissents, using the date filter | No |
| `check_treatment` | Adds Tool D's saved labels, quotes and later cases | No (most saved labels were made by AI) |
| `check_vindication` | Counts formal citations. A citation is not agreement. | No |
| `explain` | Rewords quoted lines. Code adds the case names and writes the treatment results. | Yes (if it's off, skips the rewording) |

## Data it needs
In `data_pipeline/data/`:
- `search_index.json` and `explorer_data.json` (required, in git)
- `case_info.json` (optional, in git): lines quoted from some majority opinions
- `treatments.json` (optional, not in git until labeling is done). Without it, dissents say "Not fully checked".

## Files
- `graph.py`: the agent and the calls to Ollama
- `data_tools.py`: search, word matching, date filter, citation counts and Tool D labels
- `server.py`: `POST /api/ask`, `POST /api/influence`, `GET /api/health`, plus the website and its data
- `web/index.html`: the website (Explore / What happened next? / Time machine)

Tests are in `agent_runtime/tests/`. See the main README for the settings (`OLLAMA_MODEL`, `OLLAMA_URL`, `OVERRULED_DATA`).
