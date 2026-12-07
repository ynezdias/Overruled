<div align="center">

# ⚖️ Overruled, Eventually

**A dissent loses its case. Sometimes it wins the argument years later.**

An AI agent that finds U.S. Supreme Court dissents like your question<br>
and shows how later majorities treated them.

![Python 3.10+](https://img.shields.io/badge/Python-3.10%2B-14213D?logo=python&logoColor=white)
![LangGraph](https://img.shields.io/badge/Agent-LangGraph-14213D)
![FastAPI](https://img.shields.io/badge/Server-FastAPI-14213D?logo=fastapi&logoColor=white)
![Qwen2.5 7B on Ollama](https://img.shields.io/badge/Local%20AI-Qwen2.5%207B%20on%20Ollama-14213D)
![6,366 dissents, 1955-2020](https://img.shields.io/badge/Data-6%2C366%20dissents%2C%201955--2020-B8862B)

[Run it](#1-run-the-website) · [How it works](#how-it-works) · [Results](#results) · [Known limits](#7-known-limits) · [Team](#9-team)

<picture>
  <source media="(prefers-color-scheme: dark)" srcset="docs/images/results-dark.png">
  <img src="docs/images/results-light.png" width="860" alt="The website answering 'Can a jury hear victim impact statements?'. It lists similar dissents and shows that Payne v. Tennessee (1991) adopted Justice White's dissent in Booth v. Maryland (1987).">
</picture>

</div>

## Why this project

In *Booth v. Maryland* (1987), the Court barred victim impact statements in
death penalty sentencing, and Justice White dissented. Four years later, *Payne
v. Tennessee* said the *Booth* Court was wrong.

Finding comebacks like this by hand is slow, and counting citations is
misleading, because a later Court may cite a dissent only to reject it. So we
ask one question about every later reference: **how did the later majority treat
the dissent?**

| Label | The later majority... |
|---|---|
| 🏛️ **Adopted** | uses the dissent's position and says the old majority was wrong on that point |
| 🧱 **Relied on** | uses the dissent's reasoning, without saying the old majority was wrong |
| 👍 **Favorable** | praises it, but doesn't depend on it |
| 📎 **Cited** | mentions it without judging it |
| ❌ **Cited to reject** | mentions it to disagree |
| 🚫 **Not about this dissent** | isn't referring to it (a false match) |

The full definitions are in the [labeling rules](annotation/labeling_rules.md).

## What you can do

- **🔎 Ask in plain words.** "Can a state make sodomy a crime?" finds both
  dissents in *Bowers v. Hardwick*.
- **📜 See what happened next.** Each AI label comes with the later case and a
  quote found in that opinion.
- **🕰️ Use the time machine.** Pick a "Known through" year to hide every later
  dissent, citation and label.

It doesn't predict how a case will end.

## How it works

```mermaid
flowchart LR
    Q([Your question]) --> A["<b>read_case</b><br/>AI picks legal<br/>search terms"]
    A --> B["<b>search</b><br/>20 most similar<br/>dissents"]
    B --> C["<b>check_treatment</b><br/>adds saved<br/>Tool D labels"]
    C --> D["<b>check_vindication</b><br/>counts formal<br/>citations"]
    D --> E["<b>explain</b><br/>AI rewords<br/>quotes only"]
    E --> W([Website])
    T[("<b>Tool D</b><br/>AI labels for 845<br/>later references")] -.-> C
    Y{{"🕰️ Known through year"}} -.-> B & C & D
```

- **Tool D** reads later majority opinions and labels how they treat a dissent.
  It runs ahead of time. The website shows an AI label only if its quote was
  found in the opinion. That doesn't prove the label is right.
- **Code, not AI, writes the results.** The AI that rewords quotes can't change a
  label, a count or a case name.
- **The date filter** covers search, the answer and every tab. Picking 2002 hides
  everything after 2002. The API's `as_of` date works by year: it hides that
  whole year and everything after it.

## Results

### Forecasting with the time machine

Using only what was known at a cutoff year, can a model pick the dissents a later
majority will cite in the next 10 years?

<picture>
  <source media="(prefers-color-scheme: dark)" srcset="docs/images/forecast-dark.svg">
  <img src="docs/images/forecast-light.svg" width="760" alt="Mean PR-AUC: history + text 0.121, history only 0.114, already cited before 0.092, newest first 0.041, random order 0.017.">
</picture>

Our best model beats the simple rule "already cited before" at all four cutoffs,
but the 95% interval for the difference just includes zero (-0.002 to 0.062). A
citation here can be a rejection, so this forecasts attention, not agreement.
Details: [`experiments/time_machine/`](experiments/time_machine/README.md).

### Labeling how a dissent was treated

| On our 100-row sample | Accuracy | Macro-F1 | Weighted kappa |
|---|:---:|:---:|:---:|
| Always "relied on" | 37% | 0.09 | n/a |
| Keyword rules | 30% | 0.08 | 0.01 |
| **Tool D (Qwen2.5 7B)** | **44%** | **0.30** | **0.21** |
| *Two team members (50 shared rows)* | *72% agreement* | n/a | *0.72* |

Tool D beats both baselines but is **not reliable yet**. It found only 2 of the 7
adopted dissents, and both were famous pairs we picked by hand. Between the two
team members, plain Cohen's kappa is 0.61. The answer key is Ynez's labels, the
only file that covers all 100 rows.

### Extensions

| Task | Best method | Score | Compared with |
|---|---|:---:|---|
| Predict each justice's vote (2,154 votes, 2016-2019 terms) | Gradient boosting | **68.9%** accuracy | 61.4% for always choosing the petitioner |
| Find the precedents a case cites (234 cases) | BM25 | **0.255** nDCG@10 | 0.200 for TF-IDF, 0.128 for dense embeddings |

Full tables: [`ml/README.md`](ml/README.md).

---

**Guide:** [1. Run the website](#1-run-the-website) ·
[2. Before using an AI coding agent](#2-before-using-an-ai-coding-agent) ·
[3. Full setup](#3-full-setup) · [4. All commands](#4-all-commands) ·
[5. Labeling](#5-labeling) · [6. Project layout](#6-project-layout) ·
[7. Known limits](#7-known-limits) · [8. Troubleshooting](#8-troubleshooting) ·
[9. Team](#9-team)

## 1. Run the website

You need [Python 3.10 or newer](https://www.python.org/downloads/) and
[Git](https://git-scm.com/downloads).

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

**Demo without the server (optional):** `demo_website/` runs entirely in the
browser, with no AI model. Run `python -m http.server 8080 -d demo_website`
(Windows: `py`, Mac or Linux: `python3`) and open http://localhost:8080.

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
If the download fails, get the files from the
[`data-v1` Release](https://github.com/ynezdias/Overruled/releases/tag/data-v1)
and put them in `data_pipeline/data/`. Then run it again to unzip them.

**Step 4. For Tool D's AI labels:** install and open Ollama, then run
`ollama pull qwen2.5:7b`.

## 4. All commands

| What you want | Command | Needs |
|---|---|---|
| Start the website | `python start_app.py` | Section 1 |
| Test the agent, server and date filter | `python -m pytest agent_runtime/tests -q` | Steps 1-2 |
| Test the vote model's date rules and the label scoring | `python -m pytest ml/tests -q` | Steps 1-3 |
| Ask the agent in the terminal | `cd data_pipeline/agent`, then `python graph.py "your question"`, then `cd ../..` | Steps 1-2 (Ollama optional) |
| Train and score vote prediction (extension) | `python -m ml.votes.train` | Steps 1-3 |
| Predict votes in one case (extension) | `python -m ml.votes.tool 2017_17-586` | Steps 1-3 |
| Score BM25, TF-IDF and dense search (dense only with `sentence-transformers`) | `python -m ml.retrieval.evaluate` | Steps 1-3 |
| Time-machine backtest: predict which dissents a majority cites in the next 10 years, using only earlier data (about 1.5 min) | `python -m experiments.time_machine.backtest` | Steps 1-3 |
| Test that the backtest never sees the future | `python -m pytest experiments/time_machine -q` | Steps 1-3 |

Run the test commands **separately**. The agent tests use made-up data, so the
others can fail if you run them together.

<details>
<summary><b>Tool D: make and score the treatment labels</b></summary>

If you still plan to label rows by hand, don't run these first (see section 2).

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
  `labels_agreed.csv`; until then, it prints "Not final". We don't have that file
  yet, so `evaluate` scores 86 rows and leaves out 14 ties. The results table
  above uses Ynez's labels for all 100 rows instead, with the labels in
  `treatments.json`.
- `evaluate` reads every `treatment_*.csv` in `ml/outputs/`, so it crashes on
  `treatment_cache.csv` (Tool D's cache, which has no `id` column). Copy
  only the prediction files to another folder and use `--pred-dir <folder>`.
- After running `precompute` again, commit the new `treatments.json` so the
  website shows the same labels for everyone.

</details>

<details>
<summary><b>Rebuild the data from scratch (normally not needed)</b></summary>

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

</details>

## 5. Labeling

Labeling is finished. The sample has 100 later references: 60 formal citations
and 40 plain-text mentions, including 5 well-known pairs picked by hand.

- **Plan:** three people, 50 rows each, with 25 rows shared by all.
- **What happened:** Ynez labeled all 100 rows and Sanjavan labeled 50, so
  agreement is measured on those 50.
- **Rules:** [annotation/labeling_rules.md](annotation/labeling_rules.md),
  including the test for "relied on" versus "adopted".
- **Files:** `data_pipeline/labeling/labels_<name>.xlsx`. Keep the originals
  unchanged. If we settle the 14 disagreements, the agreed labels go in a
  separate file, `labels_agreed.csv`.

`agreement.py` still expects three finished files, so it stops without printing
the two-person scores above.

## 6. Project layout

| Folder or file | What's in it |
|---|---|
| `start_app.py`, `get_data.py` | Start the website; get the big data files |
| `data_pipeline/` | Data scripts and shared data ([details](data_pipeline/README.md)) |
| `data_pipeline/agent/` | LangGraph agent, FastAPI server and website ([details](data_pipeline/agent/README.md)) |
| `data_pipeline/labeling/` | The 100 rows, label files and agreement check |
| `ml/` | Tool B (votes), Tool D (treatment) and search scores ([details](ml/README.md)) |
| `agent_runtime/` | Connects Tool D to the app, with tests ([details](agent_runtime/README.md)) |
| `annotation/` | Labeling rules |
| `demo_website/` | The demo that runs in a browser, with no server or AI model |
| `experiments/time_machine/` | The time-machine backtest, its leak tests and saved results ([details](experiments/time_machine/README.md)) |
| `docs/images/` | Pictures for this README |

**Optional settings (environment variables):** `OLLAMA_MODEL` (default
`qwen2.5:7b`), `OLLAMA_URL` (default `http://localhost:11434`) and
`OVERRULED_DATA` (use another data folder for the app and ML code).

**Server API:** `GET /api/health`, `POST /api/ask` with
`{"text": "...", "as_of": "2003-01-01"}`, and `POST /api/influence` with
`{"key": "cap_6204722#4", "as_of": "2003-01-01"}`. `as_of` is optional.

## 7. Known limits

- Tool D's labels are often wrong: they match Ynez's on 44% of the 100 rows.
  Check the quote before trusting a label.
- The 100 rows aren't a simple random sample. Report scores for this sample only.
  Agreement rests on two people and 50 rows, and one of them saw a few AI labels
  while testing the classifier, before labeling.
- The forecast counts formal citations only. It misses references such as
  *Lawrence v. Texas* on *Bowers*, and it includes citations that reject a dissent.
- Search saves only 16 key terms per dissent, so it can miss a good match if
  your question uses different words.
- The date filter hides later records, but search's word weights use all years,
  and the AI model may know about later cases.
- Lines from majority opinions are picked by simple rules. They may not be a
  case's main point, and many older cases don't have one.
- Opinions cover 1955-2020. Votes and hearings cover 2000-2019.
- Voting is an extension, and the website doesn't show it. Hearing analysis
  isn't built as a separate tool, but the vote model uses hearing data. We
  didn't complete the planned comparison with standard RAG.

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
| `MemoryError` | Close other programs and run one command at a time |
| `No module named ml` | Run the command from the main project folder |
| `ml/tests` fails when run with the other tests | Run the test commands separately |

## 9. Team

CS 541 (Artificial Intelligence), Stevens Institute of Technology, Fall 2026.

| | Area | Folder |
|---|---|---|
| **Akshara Gopakumar** | Data, first agent and website, demo website | `data_pipeline/`, `demo_website/` |
| **Ynez Dias** | ML, treatment classifier and evaluation | `ml/` |
| **Sanjavan Ghodasara** | Integration, Tool D connection, date filter, app, testing and time-machine backtest | `agent_runtime/`, `experiments/`, plus app changes in `data_pipeline/agent/` |

**Data:** [Harvard Caselaw Access Project](https://case.law),
[Cornell ConvoKit](https://convokit.cornell.edu) and the
[Supreme Court Database](http://scdb.la.psu.edu).
