"""
Classify how a later majority opinion treats an earlier dissent.

Two classifiers, same input (a passage + the dissent it is supposed to refer to):
  keyword  - regex cues; the baseline every other method must beat
  llm      - a local open-source model via Ollama (default qwen2.5:7b), prompted with
             the team's labeling rules (the "Labels" tab of labels_<name>.xlsx)

The LLM must quote the words that decided the label. If the quote is not in the
passage, the label is kept but confidence is set to 0 and `quote_found` is False,
so evaluation can count unsupported answers.

Run on the shared labeling sample:
    python -m ml.treatment.classify --method keyword
    python -m ml.treatment.classify --method llm            # needs `ollama serve` + the model
    python -m ml.treatment.classify --method llm --limit 10 # quick check
    python -m ml.treatment.classify --method llm --short    # only the pipeline's short window
By default the LLM sees a wider window taken from the full citing opinion (see wider_passage).
Writes ml/outputs/treatment_<method>[_<model>][_short].csv
"""
from __future__ import annotations

import argparse
import json
import re
import time
from functools import lru_cache

import pandas as pd
import requests

from ml.config import DATA, LABELING, LABELS, OLLAMA_MODEL, OLLAMA_URL, OUT

# ------------------------------------------------------------------ keyword baseline
CUES = [  # checked in this order; first match wins
    ("adopted", r"\b(overrul(e|ed|ing)|wrongly decided|was wrong|were wrong|should have been controlling|"
                r"should control|no longer good law|we now (hold|adopt)|abandon(ed)?)\b"),
    ("cited_to_reject", r"\b(unpersuasive|we disagree|we reject|not persuaded|mistaken|misreads?|"
                        r"misconceives?|cannot accept|we decline)\b"),
    ("relied_on", r"\bas (the )?(Justice|Chief Justice) \w+ (explained|observed|noted|recognized|wrote|pointed out)\b"),
    ("favorable", r"\b(correctly|rightly|persuasive(ly)?|we agree|thoughtful|cogent|well (stated|said))\b"),
]
CUES = [(lab, re.compile(p, re.I)) for lab, p in CUES]


def keyword_label(passage: str) -> dict:
    for lab, rx in CUES:
        m = rx.search(passage)
        if m:
            return {"label": lab, "confidence": 0.5, "quote": m.group(0), "quote_found": True}
    return {"label": "cited", "confidence": 0.3, "quote": "", "quote_found": True}


# ------------------------------------------------------------------ LLM classifier
RULES = """Label how the LATER MAJORITY opinion treats the EARLIER DISSENT named below.
Use exactly one label:
- not_about_this_dissent: the passage isn't actually referring to this dissent (wrong case, a different opinion, or a false match)
- cited: mentions the dissent without judging it, e.g. in a list of 'see' citations, or for a fact, history or procedure
- cited_to_reject: mentions the dissent in order to disagree with it
- favorable: agrees with or praises the dissent, but its own reasoning doesn't depend on it
- relied_on: uses the dissent's reasoning as one of its own reasons, WITHOUT saying the old majority was wrong
- adopted: makes the dissent's position the law: says the old majority was wrong on that point (often overrules it)

Test for relied_on vs adopted: does the later Court say the original majority was wrong on the point the dissent made? Yes = adopted. No = relied_on.
If the passage only says a case is overruled but credits a different opinion, it is not "adopted" for this dissent.
Words like "overrule" or "adopt" can appear for reasons unrelated to the dissent; read what they refer to.
Criticizing the earlier MAJORITY opinion is NOT rejecting the dissent: if the later Court attacks the old majority and then quotes the dissent, the dissent is being agreed with.
If stuck between two labels, choose the lower one (order: cited_to_reject, cited, favorable, relied_on, adopted)."""

PROMPT = """{rules}

EARLIER DISSENT: Justice {author}, dissenting in {cited_name} ({cited_year})
LATER MAJORITY: {citing_name} ({citing_year})

PASSAGE from the later majority opinion:
\"\"\"{passage}\"\"\"

Reply with only a JSON object:
{{"label": "<one of: {labels}>",
  "quote": "<the exact words from the passage (max 30 words) that decided the label>",
  "confidence": <1 = guessing, 2 = fairly sure, 3 = certain>}}"""


def ask_ollama(prompt: str, model: str, timeout: int = 600) -> str:
    body = {"model": model, "stream": False, "format": "json",
            "messages": [{"role": "user", "content": prompt}],
            "options": {"temperature": 0, "seed": 541, "num_ctx": 4096}, "keep_alive": "30m"}
    r = requests.post(f"{OLLAMA_URL}/api/chat", json=body, timeout=timeout)
    r.raise_for_status()
    return r.json()["message"]["content"]


def _norm(s: str) -> str:
    return re.sub(r"[^a-z0-9]+", " ", str(s).lower()).strip()


@lru_cache(maxsize=1)
def _majority_texts() -> dict:
    """citing case_id -> whitespace-normalized majority opinion text."""
    out = {}
    for f in ("opinions_split.csv", "opinions_older_split.csv"):
        if (DATA / f).exists():
            ops = pd.read_csv(DATA / f, usecols=["case_id", "kind", "text"])
            for cid, t in ops.loc[ops["kind"] == "majority", ["case_id", "text"]].itertuples(index=False):
                if isinstance(t, str) and len(t) > len(out.get(cid, "")):
                    out[cid] = re.sub(r"\s+", " ", t)
    return out


def wider_passage(row: dict, before: int = 1200, after: int = 1500) -> str:
    """The passage plus more of the citing opinion around it. The pipeline's ~600-750
    character window can stop before the decisive sentence (e.g. Lawrence's "should have been
    controlling in Bowers" comes ~400 characters after the passage ends)."""
    p = re.sub(r"\s+", " ", str(row["passage"])).strip()
    text = _majority_texts().get(row["citing_case"], "")
    for probe in (p[20:140], p[len(p) // 2: len(p) // 2 + 120], p[-140:-20]):
        i = text.find(probe) if len(probe) > 40 else -1
        if i >= 0:
            start = max(0, i - (p.find(probe)) - before)
            end = min(len(text), i - p.find(probe) + len(p) + after)
            return text[start:end]
    return p


def llm_label(row: dict, model: str = OLLAMA_MODEL, wide: bool = True) -> dict:
    passage = wider_passage(row) if wide else str(row["passage"])
    row = {**row, "passage": passage}
    prompt = PROMPT.format(rules=RULES, author=row["dissent_author"], cited_name=row["cited_name"],
                           cited_year=_year(row["cited_year"]), citing_name=row["citing_name"],
                           citing_year=_year(row["citing_year"]), passage=passage[:4500],
                           labels=", ".join(LABELS))
    raw = ""
    for attempt in range(3):
        try:
            raw = ask_ollama(prompt, model)
            out = json.loads(raw)
            break
        except (json.JSONDecodeError, requests.RequestException):
            if attempt == 2:
                return {"label": "", "confidence": 0.0, "quote": "", "quote_found": False, "raw": raw[:300]}
            time.sleep(1)
    label = str(out.get("label", "")).strip().lower()
    if label not in LABELS:
        label = ""
    quote = str(out.get("quote", "")).strip()
    found = bool(quote) and _norm(quote) in _norm(row["passage"])
    try:
        conf = {1: 0.33, 2: 0.67, 3: 1.0}.get(int(out.get("confidence", 1)), 0.33)
    except (TypeError, ValueError):
        conf = 0.33
    return {"label": label, "confidence": conf if found else 0.0, "quote": quote, "quote_found": found}


def _year(y) -> str:
    try:
        return str(int(float(y)))
    except (TypeError, ValueError):
        return "?"


def classify(rows: pd.DataFrame, method: str, model: str = OLLAMA_MODEL, wide: bool = True,
             save_to=None) -> pd.DataFrame:
    """If save_to is given, rows already in that file are skipped and each new row is
    appended as soon as it is labeled, so a stopped run resumes where it left off."""
    done = pd.read_csv(save_to) if save_to is not None and save_to.exists() else pd.DataFrame()
    have = set(done["id"]) if len(done) else set()
    out = []
    for i, r in enumerate(rows.to_dict("records"), 1):
        if r["id"] in have:
            continue
        res = keyword_label(str(r["passage"])) if method == "keyword" else llm_label(r, model, wide)
        res.pop("raw", None)
        row = {"id": r["id"], **res}
        out.append(row)
        if save_to is not None:
            pd.DataFrame([row]).to_csv(save_to, mode="a", header=not save_to.exists(), index=False)
        if method == "llm":
            print(f"  {i}/{len(rows)} {r['id']}: {res['label'] or '(failed)'}", flush=True)
    return pd.concat([done, pd.DataFrame(out)], ignore_index=True)


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--method", choices=["keyword", "llm"], default="keyword")
    ap.add_argument("--model", default=OLLAMA_MODEL)
    ap.add_argument("--sample", default=str(LABELING / "labeling_sample_v1.csv"))
    ap.add_argument("--limit", type=int)
    ap.add_argument("--short", action="store_true", help="LLM sees only the pipeline's short passage")
    a = ap.parse_args()

    rows = pd.read_csv(a.sample)
    if a.limit:
        rows = rows.head(a.limit)
    OUT.mkdir(parents=True, exist_ok=True)
    name = "keyword" if a.method == "keyword" else f"llm_{a.model.replace(':', '-')}" + ("_short" if a.short else "")
    path = OUT / f"treatment_{name}.csv"
    if a.method == "keyword" and path.exists():
        path.unlink()                                   # cheap: always redo
    wide = a.method == "llm" and not a.short
    if wide:   # widen every passage first, then free the opinion texts before the model needs the RAM
        rows["passage"] = [wider_passage(r) for r in rows.to_dict("records")]
        _majority_texts.cache_clear()
    preds = classify(rows, a.method, a.model, wide=False, save_to=path)
    preds.to_csv(path, index=False)
    print(f"\n{len(preds)} rows -> {path}")
    print(preds["label"].value_counts().to_string())
    if a.method == "llm":
        print(f"quote found in passage: {preds['quote_found'].mean():.0%}")


if __name__ == "__main__":
    main()
