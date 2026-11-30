# Data pipeline: Overruled, Eventually

Builds the dataset for predicting Supreme Court dissents and whether they are later vindicated.
All sources are free. The main data files are in git and the big ones are in a GitHub Release, so you
normally don't need to rebuild anything. **Start with the [main README](../README.md).**

## Rebuild (normally not needed)
Use a **separate copy** of the repo, because this overwrites the shared files in `data/`. Mac, Linux or WSL only.
```bash
python3 -m venv .venv
.venv/bin/pip install -r requirements.txt
./run_all.sh                     # every step (the 1955-1999 download takes ~30-60 min or more)
```
Every step caches its downloads, so reruns skip finished work.

## Data in this repo (no download needed)
Everything below is in `data/` after `git clone`. Load with pandas, e.g. `pd.read_csv("data/dissents.csv.gz")`.

| File | One row per | Used for |
|---|---|---|
| `cases_clean.csv` | case, 2000-2019 (1,409) with winner, # dissents, `date_argued`, `date_decided` | voting analysis |
| `votes_clean.csv` | justice vote per case, with dates | voting analysis |
| `case_dates.csv` | Harvard case, 1955-2020: argued / reargued / decided dates | time gating |
| `dissents.csv.gz` | dissent, 1955-2020 (6,366) with full text | dissent tool (A) |
| `dissent_labels.csv` | dissent: later majority cites, years to first cite | influence tool (D) |
| `vindication_hits.csv` | later majority citing a dissent ("(X, J., dissenting)"), with the passage | treatment classifier |
| `prose_mentions.csv` | later majority discussing a dissent in prose, with the passage (candidates) | treatment classifier |
| `case_info.json` | case: the question decided and the holding, quoted | agent, Explorer |
| `explorer_data.json`, `search_index.json` | data for the agent and the Explorer page | agent |
| `scdb_cites.csv` | docket -> U.S. / S. Ct. citation (2000-2019 gaps) | pipeline |
| `opinions_split.csv.gz` (Release) | opinion 2000-2020 (majority, dissent, concurrence) with full text and `opinion_key` | influence tool (D): reading later majorities |
| `opinions_older_split.csv.gz` (Release) | opinion 1955-1999, same columns | influence tool (D) |
| `citations_all.csv.gz`, `citations_older.csv.gz` (Release) | citation made by an opinion (2000-2020 and 1955-1999) | search scores |
| `utterances.csv.gz` (Release) | line spoken at oral argument, 2000-2019, with speaker and side | vote prediction |

Keys: `case_id` (ConvoKit id like `2018_17-646`, or `cap_<id>` for 1955-1999 cases) and `opinion_key` (`case_id#n`) link dissents, labels and hits.

**The five `.csv.gz` files marked "Release" are too big for a normal push.** Download them from the repo's GitHub Release **`data-v1`** (Releases, on the right side of the repo page) and put them in `data_pipeline/data/`, then run `python get_data.py` from the main folder to unzip them (the code reads the `.csv` files). With the GitHub CLI, `get_data.py` downloads them too.

All files come from the same build, so `opinion_key` matches across `dissents`, `opinions_*`, `dissent_labels` (`opinion_key`) and `vindication_hits` (`dissent_key`).

**Not in the repo:** intermediate files (unsplit opinions, raw tables) and the download caches. Rebuild everything with `./run_all.sh` if you need them.

## Steps
| Script | What it does | Output (in `data/`) |
|---|---|---|
| `step1_convokit.py` | Oral argument transcripts + each justice's vote, 2000-2019 (ConvoKit, Cornell) | `cases.csv`, `votes.csv`, `utterances.csv` |
| `step1b_clean.py` | One row per case (re-argued cases appear twice); unclear outcomes left blank | `cases_clean.csv`, `votes_clean.csv` |
| `step2_cap.py` | Opinion text (majority / dissents / concurrences) + citations, matched by docket (Harvard Caselaw Access Project) | `opinions.csv`, `citations.csv` |
| `step2c_fill_gaps.py` | Fills cases Harvard has without docket numbers, via S. Ct. citations (`scdb_cites.txt`) | `opinions_all.csv`, `citations_all.csv` |
| `step2b_split.py` | Splits opinions that came merged into one block, at headings like "Justice X, ..., dissenting." | `opinions_split.csv` |
| `step2d_older.py` | All full opinions 1955-1999 (U.S. Reports) | `opinions_older.csv`, `opinions_older_split.csv` |
| `step3_vindication.py` | Later majority opinions citing a dissent, in full ("540 U. S. 1 (Stevens, J., dissenting)") or short form ("Grady, 495 U. S., at 526 (Scalia, J., dissenting)") | `vindication_hits.csv`, `dissent_labels.csv` |
| `step3b_prose_mentions.py` | Later majorities discussing a dissent in prose ("In his dissenting opinion in Bowers Justice Stevens...") - candidates only | `prose_mentions.csv` |
| `step4_dates.py` | Argued / reargued / decided dates from Harvard's case headers; adds them to the case and vote tables | `case_dates.csv`, columns in `cases_clean.csv`, `votes_clean.csv` |
| `export_case_info.py` | The question each case decided and its holding, quoted from the majority opinion | `case_info.json` |
| `export_explorer.py`, `export_search_index.py` | Data for the agent and the Dissent Explorer page | `explorer_data.json`, `search_index.json` |
| `build_labeling_sample.py` | The shared 100-row labeling sample (already committed; don't rebuild unless we agree to a v2) | `labeling/labeling_sample_v1.csv` |
| `step2_courtlistener.py` | Not used yet. For 2020+ opinions; needs `COURTLISTENER_TOKEN`; heavily rate limited | |

Run everything with `./run_all.sh`, but read "Rebuild" above first.

## Labeling (`labeling/`)
- `labeling_sample_v1.csv`: 100 passages where a later majority refers to an earlier dissent (60 citation-format, 40 prose)
- `labels_<name>.xlsx`: one file per person, with a label dropdown and a guide tab. Label on your own; don't look at others' labels first.
- `agreement.py`: raw agreement, Cohen's kappa per pair, Fleiss' kappa, and `disagreements.csv` for discussion

## Current numbers
- 1,409 argued cases with transcripts + votes (2000-2019); ConvoKit has nothing after 2019
- 17,770 opinions with text (1955-2020); 6,366 dissents
- 482 dissents cited by a later majority (>= 2 years later, 7.6%); median 8 years to first citation
- 160 more candidate references found in prose (step 3b), to be labeled
- Argued date for 89% and decided date for 90% of the 1,409 cases

## Known gaps
- 145 of the 1,409 cases have no opinion text (mostly 2010 and 2012 terms; Harvard only has placeholders)
- "Vindicated" currently means "cited by a later majority", not necessarily approved. Next: tiers (cited / approved / overruled)
- "supra" cites without a volume number are still not counted
- `scdb_cites.txt` (in git) maps our 2000-2019 dockets to their U.S. / S. Ct. citations, from the Supreme Court Database (scdb.la.psu.edu blocks script downloads)
