# Overruled, Eventually

An AI agent that finds past U.S. Supreme Court dissents like your question, and
shows how later majorities treated them: **adopted, relied on, favorable, only
cited or rejected**. It shows the later case, a quote when there is one, and
whether AI or people chose the label. It doesn't predict how a case will end.

CS 541 (Artificial Intelligence), Stevens Institute of Technology, Fall 2026.

**Contents:** [Run the website](#1-run-the-website) |
[Before using an AI coding agent](#2-before-using-an-ai-coding-agent) |
[Full setup](#3-full-setup) | [All commands](#4-all-commands) |
[Labeling](#5-labeling) | [How it works](#6-how-it-works) |
[Known limits](#7-known-limits) | [Troubleshooting](#8-troubleshooting) |
[Team](#9-team)

## 1. Run the website

You need [Python 3.10 or newer](https://www.python.org/downloads/) and
[Git](https://git-scm.com/downloads). While this repo is private, you also need
access to it.

```
git clone https://github.com/ynezdias/Overruled.git
cd Overruled
```

- **Mac or Linux:** `python3 start_app.py`
- **Windows:** `py start_app.py`

It opens http://localhost:8000, which only works on your computer. The first run
needs internet to install a few packages. The data for search is already in the
repo. Press **Ctrl+C** to stop. Options: `--port 8001`, `--no-browser`.

**Live AI (optional):** install [Ollama](https://ollama.com/download), open it
and run `ollama pull qwen2.5:7b` (4.7 GB). Then start the website again.
Without it, search matches the words in your question.

**Treatment labels:** the website reads them from
`data_pipeline/data/treatments.json`, which is in the repo (made Nov 30 by Tool
D with `qwen2.5:7b`). Most labels are AI-made, so the website marks them as "AI
label". 2 of the 845 references couldn't get an AI label, so those dissents say
**"Not fully checked"**.

**Example:** "Can a state make sodomy a crime?" finds both dissents in *Bowers
v. Hardwick*. Use **Known through** at the top to pick a year.

## 2. Before using an AI coding agent

If you are an AI agent, follow these rules:

1. **Never fill in or change `data_pipeline/labeling/labels_*.xlsx`.** People
   must do this, or comparing people with AI means nothing.
2. **Labeling is finished** (Dec 2: Ynez 100 rows, Sanjavan 50, Akshara none).
   If anyone labels more rows later, they must not look at the AI's labels
   first. That includes `treatments.json`, anything in `ml/outputs/`, and the
   output of `ml.treatment.classify`, `ml.treatment.tool` and
   `agent_runtime.precompute`.
3. **Don't run `build_labeling_sample.py`.** Everyone labels the rows in `labeling_split.csv`.
4. **Don't run `run_all.sh` or the pipeline's `step*.py` and `export_*.py` files
   in this copy** unless the team agrees. They overwrite shared data. Use
   `get_data.py` instead.
5. **Don't mix data from different builds.** Dissent IDs (`case_id#n`) depend on
   row order.
6. "Cited" doesn't mean agreement. Don't describe a citation as a win.
7. Work on your own branch. Before changing a teammate's folder, ask them.

To start the website, use section 1. To do anything else, do section 3 first.
Unless section 4 says otherwise, run commands from the **main project folder**.

## 3. Full setup

You need this for the tests, models and labels, but not for the website.

**Step 1. Make a Python environment:**

Mac or Linux:
```
python3 -m venv data_pipeline/.venv
source data_pipeline/.venv/bin/activate
```
Windows (PowerShell):
```
py -m venv data_pipeline\.venv
data_pipeline\.venv\Scripts\Activate.ps1
```
Do the second line again in every new terminal. After that, `python` works the
same on every system. If PowerShell blocks it, first run
`Set-ExecutionPolicy -Scope Process Bypass`.

**Step 2. Install the packages:**
```
python -m pip install -r data_pipeline/agent/requirements.txt -r ml/requirements.txt -r agent_runtime/requirements.txt
```

**Step 3. Get the big data files** (about 130 MB to download, 450 MB unzipped):
```
python get_data.py
```
While the repo is private, this needs the [GitHub CLI](https://cli.github.com)
and `gh auth login`. Or download the files from the
[`data-v1` Release](https://github.com/ynezdias/Overruled/releases/tag/data-v1)
into `data_pipeline/data/`, then run it again to unzip them.

**Step 4. For Tool D's AI labels:** install and open Ollama, then run
`ollama pull qwen2.5:7b`.

## 4. All commands

| What you want | Command | Needs |
|---|---|---|
| Start the website | `python start_app.py` | Section 1 |
| Test the agent, server and date filter | `python -m pytest agent_runtime/tests -q` | Steps 1-2 |
| Test the vote model's date rules | `python -m pytest ml/tests -q` | Steps 1-3 |
| Ask the agent in the terminal | `cd data_pipeline/agent`, then `python graph.py "your question"`, then `cd ../..` | Steps 1-2 (Ollama optional) |
| Train and score vote prediction (extension) | `python -m ml.votes.train` | Steps 1-3 |
| Predict votes in one case (extension) | `python -m ml.votes.tool 2017_17-586` | Steps 1-3 |
| Score BM25, TF-IDF and dense search (dense only with `sentence-transformers`) | `python -m ml.retrieval.evaluate` | Steps 1-3 |
| Time-machine backtest: predict which dissents a majority cites in the next 10 years, using only earlier data (about 1.5 min) | `python -m experiments.time_machine.backtest` | Steps 1-3 |
| Test that the backtest never sees the future | `python -m pytest experiments/time_machine -q` | Steps 1-3 |
| Check how often people agree | `python data_pipeline/labeling/agreement.py` | Steps 1-2 and **3 finished label files** |

Run the two test commands **separately**. The first one uses made-up data, so the
second one fails if you run them together.

### Only after all three label files are finished

| What you want | Command | Needs |
|---|---|---|
| Label the 100 rows with keywords (baseline) | `python -m ml.treatment.classify --method keyword` | Steps 1-2 |
| Label the 100 rows with AI | `python -m ml.treatment.classify --method llm` | Steps 1-4 |
| Score both against people's labels | `python -m ml.treatment.evaluate` | Both commands above |
| Make the website's labels | `python -m agent_runtime.precompute` | Steps 1-4 |
| See Tool D's result for Stevens's dissent in *Bowers* | `python -m ml.treatment.tool` | Steps 1-4 |

- `precompute` covers 593 dissents and 845 later references, so it can take
  hours. You can stop it and run it again later. It saves the labels in
  `treatments.json`.
- If the AI can't label a reference, it stays blank. A dissent with no other
  label we can show then says "Not fully checked". Other dissents aren't
  affected. Running `precompute` again retries the blank ones.
- Both AI commands reuse old answers. After changing the model or prompt, move
  `ml/outputs/` somewhere else first.
- Run `precompute` before opening *Bowers* with `ml.treatment.tool`. If Ollama
  is off, that command saves a keyword guess. `precompute` removes those guesses.
- `evaluate` uses the agreed labels in `data_pipeline/labeling/labels_agreed.csv`
  (columns `id`, `label`) first. Otherwise it uses the label most people chose.
  It never breaks ties: tied rows are left out and listed in
  `ml/outputs/unresolved_rows.csv`. Failed AI answers count as wrong, not
  "cited". Scores are final once every row labeled by 2+ people is in
  `labels_agreed.csv`; until then, it prints "Not final".
- `evaluate` reads every `treatment_*.csv` in `ml/outputs/`, so it crashes on
  `treatment_cache.csv` (Tool D's cache, which has no `id` column). Copy
  only the prediction files to another folder and use `--pred-dir <folder>`.
- After running `precompute` again, commit the new `treatments.json` so the
  website shows the same labels for everyone.

### Rebuild the data from scratch (normally not needed)

Use a **separate copy** of the repo, because this overwrites shared data. It
needs Mac, Linux or WSL and takes about an hour or more. Don't set
`PYTHONUNBUFFERED`, or it can stop partway. Make the environment in step 1, then:
```
python -m pip install -r data_pipeline/requirements.txt
./data_pipeline/run_all.sh
```
It worked if it ends with `ALL DONE`. This creates new files and doesn't replace
the `data-v1` Release. A new build may not match the shared files exactly, so
don't mix the two.

## 5. Labeling

1. Read [annotation/labeling_rules.md](annotation/labeling_rules.md). Don't
   start until everyone agrees on the rules.
2. Fill in your 50 rows (listed in `data_pipeline/labeling/labeling_split.csv`) in
   your own file, `data_pipeline/labeling/labels_<name>.xlsx`. Leave the other rows blank.
   25 rows are shared by all three of us to measure agreement; the other 25 are yours alone.
   Don't use AI, open the app with real labels, or look at anyone else's answers.
3. When all three files are finished, run the agreement check. Until then it
   lists each file's blank or invalid rows and prints no kappa. Add `--partial`
   for a preliminary look at rows labeled so far (don't report those numbers).
4. Discuss the disagreements. Keep everyone's original files, and save the
   agreed labels in a separate file.

## 6. How it works

```
question -> read_case -> search -> check_treatment -> check_vindication -> explain -> website
            (AI)         (data)    (saved Tool D      (citation counts)    (AI rewords
                                    labels)                                 quotes only)
```

- **Tool D** reads later majority opinions and labels how they treat a dissent.
  It runs ahead of time. The website shows an AI label only if its quote was
  found in the opinion. That doesn't prove the label is right.
- Code, not AI, writes the treatment results, so the AI that rewords quotes
  can't change a label.
- **Date filter:** picking 2002 hides later dissents, citations and labels in
  search, the answer and every tab. The API's `as_of` date works by year: it
  hides that whole year and everything after it.

| Folder or file | What's in it |
|---|---|
| `start_app.py`, `get_data.py` | Start the website; get the big data files |
| `data_pipeline/` | Data scripts and shared data ([details](data_pipeline/README.md)) |
| `data_pipeline/agent/` | LangGraph agent, FastAPI server and website ([details](data_pipeline/agent/README.md)) |
| `data_pipeline/labeling/` | The 100 rows, label files and agreement check |
| `ml/` | Tool B (votes), Tool D (treatment) and search scores ([details](ml/README.md)) |
| `agent_runtime/` | Connects Tool D to the app, with tests ([details](agent_runtime/README.md)) |
| `annotation/` | Labeling rules |
| `experiments/time_machine/` | The time-machine backtest, its leak tests and saved results |

**Optional settings (environment variables):** `OLLAMA_MODEL` (default
`qwen2.5:7b`), `OLLAMA_URL` (default `http://localhost:11434`) and
`OVERRULED_DATA` (use another data folder for the app and ML code).

**Server API:** `GET /api/health`, `POST /api/ask` with
`{"text": "...", "as_of": "2003-01-01"}`, and `POST /api/influence` with
`{"key": "cap_6204722#4", "as_of": "2003-01-01"}`. `as_of` is optional.

## 7. Known limits

- On the 100 labeled rows, the AI's labels match Ynez's labels 44% of the time.
  Its weighted kappa is 0.21, compared with 0.61 between two people, so check
  the quote before trusting a label.
- The 100 rows aren't a simple random sample. Report scores for this sample only.
- Search saves only 16 key terms per dissent, so it can miss a good match if
  your question uses different words.
- The date filter hides later records, but search's word weights use all years,
  and the AI model may know about later cases.
- Lines from majority opinions are picked by simple rules. They may not be a
  case's main point, and many older cases don't have one.
- Opinions cover 1955-2020. Votes and hearings cover 2000-2019.
- Voting is an extension, and the website doesn't show it. Hearing analysis
  isn't built as a separate tool, but the vote model uses hearing data. The RAG
  and agent comparison isn't done yet.

## 8. Troubleshooting

| Problem | Try this |
|---|---|
| "Port 8000 is already in use" | The app may already be open at http://localhost:8000. If not, add `--port 8001`. |
| "Live AI: OFF" | Open Ollama and run `ollama pull qwen2.5:7b`. The website still works without it. |
| Every dissent says "Not fully checked" | Your copy is old or `treatments.json` is missing: run `git pull` |
| The page won't load | Keep the terminal open while you use the website |
| `FileNotFoundError` or "No objects to concatenate" | Run `python get_data.py` |
| `precompute` says opinion files are missing | Run `python get_data.py` |
| `No module named ...` | Activate the environment, then do step 2 in section 3 |
| `No module named ml` | Run the command from the main project folder |
| `ml/tests` fails when run with the other tests | Run the two test commands separately |

## 9. Team

| Area | Owner | Folder | Original branch |
|---|---|---|---|
| Data, first agent and website | Akshara Gopakumar | `data_pipeline/` | `data-pipeline` |
| ML, treatment classifier and evaluation | Ynez Dias | `ml/` | `ml-ai` |
| Integration, Tool D connection, date filter, app and testing | Sanjavan Ghodasara | `agent_runtime/`, plus app changes in `data_pipeline/agent/` | `agent-runtime`, `annotation-rules` |

Data: Harvard Caselaw Access Project, Cornell ConvoKit and the Supreme Court
Database.
