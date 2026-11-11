# Data pipeline: Overruled, Eventually

Builds the dataset for predicting Supreme Court dissents and whether they are later vindicated.
All sources are free. Data files are not in git; rebuild them with the scripts.

## Setup
```bash
python3 -m venv .venv
.venv/bin/pip install -r requirements.txt
./run_all.sh                     # steps 1-2d (the 1955-1999 download takes ~30-60 min)
.venv/bin/python step3_vindication.py
```
Every step caches its downloads, so reruns skip finished work.

## Steps
| Script | What it does | Output (in `data/`) |
|---|---|---|
| `step1_convokit.py` | Oral argument transcripts + each justice's vote, 2000-2019 (ConvoKit, Cornell) | `cases.csv`, `votes.csv`, `utterances.csv` |
| `step1b_clean.py` | One row per case (re-argued cases appear twice); unclear outcomes left blank | `cases_clean.csv`, `votes_clean.csv` |
| `step2_cap.py` | Opinion text (majority / dissents / concurrences) + citations for our cases, matched by docket (Harvard Caselaw Access Project) | `opinions.csv`, `citations.csv` |
| `step2c_fill_gaps.py` | Fills cases Harvard has without docket numbers, via S. Ct. citations from the Supreme Court Database (`data/scdb_cites.csv`) | `opinions_all.csv`, `citations_all.csv` |
| `step2b_split.py` | Splits opinions that came merged into one block, at headings like "Justice X, ..., dissenting." | `opinions_split.csv` |
| `step2d_older.py` | All full opinions 1955-1999 (U.S. Reports) for the vindication labels | `opinions_older.csv`, `citations_older.csv` |
| `step3_vindication.py` | Finds later majority opinions citing a dissent ("(Name, J., dissenting)") and labels each dissent | `vindication_hits.csv`, `dissent_labels.csv` |
| `step2_courtlistener.py` | Not used yet. For 2020+ opinions; needs `COURTLISTENER_TOKEN` env var; heavily rate limited | |

## Current numbers
- 1,409 argued cases with transcripts + votes (2000-2019); ConvoKit has nothing after 2019
- 17,770 opinions with text (1955-2020); 6,366 dissents
- 382 dissents cited by a later majority (>= 2 years later); median 8 years to first citation

## Known gaps
- 145 of the 1,409 cases have no opinion text (mostly 2010 and 2012 terms; Harvard only has placeholders)
- "Vindicated" currently means "cited by a later majority", not necessarily approved. Next: tiers (cited / approved / overruled)
- Short-form cites ("Smith, supra (Stevens, J., dissenting)") are not counted yet
- `scdb_cites.txt` (in git) maps our 2000-2019 dockets to their U.S. / S. Ct. citations, from the Supreme Court Database (scdb.la.psu.edu blocks script downloads)
