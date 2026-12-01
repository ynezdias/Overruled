# ML / AI: Overruled, Eventually

Owner: Ynez. Vote prediction (Tool B), treatment classification and the vindication
score (Tool D), and the evaluation of retrieval.

**For setup, data and which commands are safe before labeling is done, see the [main README](../README.md).**

Everything reads the shared data (get the big files with `python get_data.py`; in `data_pipeline/data/`;
set `OVERRULED_DATA` to use another folder). Outputs go to `ml/outputs/` (not in git).

## Setup
```bash
# from the repo root, using the pipeline's venv
data_pipeline/.venv/bin/pip install -r ml/requirements.txt      # Windows: .venv/Scripts/
ollama pull qwen2.5:7b                                           # only for the LLM classifier
```

## What's here
| File | What it does |
|---|---|
| `schemas.py` | **The output shape of Tool B and Tool D** (JSON-safe dataclasses). Every response has `as_of` and `dates_used` for the date gate. |
| `votes/features.py` | Features per (case, justice) known on the argument day: past votes (only cases decided earlier) + who each justice questioned at the hearing |
| `votes/train.py` | Trains and scores the vote models, split by term: train 2000-12, validate 2013-15, test 2016-19 |
| `votes/tool.py` | **Tool B** `predict_votes(case_id, as_of)`. Refits on cases decided before `as_of` on every call, so it can't leak. |
| `treatment/classify.py` | Labels how a later majority treats a dissent: keyword baseline, and a local LLM (Ollama) prompted with our labeling rules. The LLM must quote its evidence. |
| `treatment/evaluate.py` | Scores the classifiers against our human labels. Answer key: `labels_agreed.csv` first, else a single labeler or a clear majority; ties are left out and listed, never broken automatically. Failed AI answers count as wrong, with coverage reported. Scores on all rows and without the hand-picked pairs. |
| `treatment/score.py` | The vindication score (0-1) from a dissent's treatments. Weights are a team decision; edit them there. |
| `treatment/tool.py` | **Tool D** `dissent_influence(dissent_key, as_of)`: treatments with quotes + the score |
| `retrieval/evaluate.py` | P@K, R@K, nDCG@K for BM25 / TF-IDF / dense retrieval, using the cases each opinion cites as relevance labels |
| `tests/test_no_leak.py` | Proves no feature uses data from on or after `as_of` |
| `tests/test_evaluate.py` | Checks the answer-key rules and failed-answer scoring on made-up labels |

## Run
```bash
python -m ml.votes.train                          # vote prediction metrics
python -m ml.votes.tool <case_id>                 # Tool B output for one case
python -m ml.treatment.classify --method keyword
python -m ml.treatment.classify --method llm      # needs Ollama running
python -m ml.treatment.evaluate                   # needs filled-in label files
python -m ml.treatment.tool [<dissent_key>]       # Tool D output (default: Stevens in Bowers)
python -m ml.retrieval.evaluate
python -m pytest ml/tests -q
```

## For the agent (Sanjavan / Akshara)
```python
from ml.votes.tool import predict_votes            # -> VotePrediction
from ml.treatment.tool import dissent_influence    # -> DissentInfluence
predict_votes("2017_17-586").to_dict()
dissent_influence("cap_...#1", as_of="2010-01-01").to_dict()
```
Both return plain dicts via `.to_dict()`; shapes are in `schemas.py`.

## Results (first run, 19 Nov 2026)

### Vote prediction (Tool B): test terms 2016-2019, 2,154 votes
| Method | Vote accuracy | Precision | Recall | F1 | Macro F1 | Case accuracy |
|---|---|---|---|---|---|---|
| Always petitioner | 0.614 | 0.614 | 1.000 | 0.761 | 0.381 | 0.664 |
| Justice's own history | 0.614 | 0.614 | 1.000 | 0.761 | 0.381 | 0.664 |
| Logistic regression | 0.655 | 0.661 | 0.900 | 0.762 | 0.566 | 0.664 |
| **Gradient boosting** | **0.689** | 0.700 | 0.865 | **0.774** | **0.639** | **0.684** |

The strongest signals are from the hearing: justices question the side they vote against more.
Smoothed past rates add little because nearly every justice votes for the petitioner more than half the time.
Not yet included: Martin-Quinn scores, issue area.

### Retrieval: 234 queries (2016-2019 cases), ~19 cited precedents each, 8,101 opinions
| System | P@5 | R@10 | nDCG@5 | nDCG@10 | nDCG@20 |
|---|---|---|---|---|---|
| **BM25** | **0.256** | **0.136** | **0.297** | **0.255** | **0.241** |
| TF-IDF | 0.197 | 0.113 | 0.228 | 0.200 | 0.190 |
| Dense (all-MiniLM-L6-v2) | 0.131 | 0.075 | 0.146 | 0.128 | 0.121 |

The small general-purpose embedding model, which reads only the first 2,000 characters, loses to keyword search on legal text.
To try next: a legal-domain embedding model, and chunking whole opinions.
The RAG and agent rows will use the same harness once the agent loop is in place.

### Treatment classification: 100-row labeling sample
**Not scored yet: the human labels aren't in.** Label distribution so far:

| Classifier | cited | cited_to_reject | favorable | relied_on | adopted | failed |
|---|---|---|---|---|---|---|
| Keyword | 93 | 0 | 1 | 1 | 5 | 0 |
| LLM (qwen2.5:7b, wide context) | 38 | 19 | 0 | 38 | 4 | 1 |

- LLM quote found in the passage: 92%.
- Known adoptions in the sample: the LLM labels all 5 as relied_on or adopted (Dixon←Grady and Lawrence←Bowers as adopted). The keyword baseline labels all 5 as plain cited.
- Context matters. With the pipeline's ~700-character window, Lawrence←Bowers was labeled `cited_to_reject`. The decisive sentence ("should have been controlling") comes after the window ends. The classifier now reads ~2,700 characters from the full opinion.
- `relied_on` may be over-used (38%); check this once human labels exist.

### Tool D example: Stevens's dissent in Bowers v. Hardwick (1986)
`dissent_influence` returns `adopted` by Lawrence v. Texas (2003), with the quote "Bowers v. Hardwick should be and now is overruled".
That gives a vindication score of 1.0, 17 years later.

## Notes
- Runtime: the LLM takes ~45 s per row on a CPU laptop with 7 GB RAM. Labeling all ~640 references needs a GPU (e.g. Colab).
- `run_remaining.sh` runs the slow jobs one at a time, so the 7B model has enough RAM.
- On Windows, run the pipeline with `.venv/Scripts/python.exe` instead of `.venv/bin/python`.
