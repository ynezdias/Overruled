# Overruled, Eventually
An AI Agent for Discovering and Predicting the Future Influence of Supreme Court Dissents

An agent that reads Supreme Court cases, analyzes the dissents, looks at how
each justice tends to vote and what the other side argued, and estimates
whether a dissent's reasoning will later be adopted by a majority.
CS 541 (Artificial Intelligence), Stevens Institute of Technology, Fall 2026.

## Run the website on your computer

You need [Python 3.10 or newer](https://www.python.org/downloads/) and
[Git](https://git-scm.com/downloads). The data the website needs is in this repo.

1. Download the project:
   ```
   git clone https://github.com/ynezdias/Overruled.git
   cd Overruled
   ```
2. Start it:
   - **Mac or Linux:** `python3 start_app.py`
   - **Windows:** `py start_app.py`

It opens at http://localhost:8000. The first run needs internet and may take a
few minutes. Press **Ctrl+C** to stop it. Only your computer can open that link.

**For live AI (optional):** install [Ollama](https://ollama.com/download), open
it, then run `ollama pull qwen2.5:7b` (a 4.7 GB download) and start the website
again. It's slower on older laptops. Without it, the website matches the words
in your question instead.

| Problem | Try this |
|---|---|
| Port 8000 is already in use | Add `--port 8001` to the end of the start command |
| Dissents say "Not fully checked" | The treatment labels aren't ready, or your copy is old: run `git pull` |
| The page won't load | Keep the terminal window open while you use the website |

## Team

| Area | Owner | Branch / folder |
|---|---|---|
| Data | Akshara Gopakumar | `data-pipeline` / `data_pipeline/` |
| ML / AI | Ynez Dias | |
| Agent runtime and app | Sanjavan Ghodasara | `agent-runtime` / `agent_runtime/` |

Each part is developed on its own branch and merged into `main` when it works.
