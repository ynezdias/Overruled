"""
Run Tool D on every dissent that a later majority refers to, and save the answers
to data_pipeline/data/treatments.json for the agent and website.

    data_pipeline/.venv/bin/python -m agent_runtime.precompute             # everything
    data_pipeline/.venv/bin/python -m agent_runtime.precompute --limit 3   # quick check
    data_pipeline/.venv/bin/python -m agent_runtime.precompute --match Bowers

Needs Ollama running, and the full opinions (opinions_split.csv and
opinions_older_split.csv, built by run_all.sh). Safe to stop and rerun: finished answers come from Tool D's
cache. The cache does not notice prompt or model changes, so move
ml/outputs/treatment_cache.csv away after changing either one.
"""
from __future__ import annotations

import argparse
import json
import os
import time
from datetime import date

import pandas as pd
import requests

from agent_runtime.influence import RESULTS, load
from ml.config import DATA, OLLAMA_MODEL, OLLAMA_URL
from ml.treatment import tool


OPINIONS = ("opinions_split.csv", "opinions_older_split.csv")


def missing_opinions() -> list[str]:
    """Without these, Tool D quietly reads a much shorter passage and caches weaker labels."""
    return [f for f in OPINIONS if not (DATA / f).exists()]


def model_ready() -> bool:
    try:
        tags = requests.get(f"{OLLAMA_URL}/api/tags", timeout=5).json().get("models", [])
    except (requests.RequestException, ValueError):
        return False
    return any(m.get("name") in (OLLAMA_MODEL, f"{OLLAMA_MODEL}:latest") for m in tags)


def drop_keyword_rows() -> int:
    """Tool D caches its keyword fallback, which would stop the AI from ever labeling those rows."""
    if not tool.CACHE.exists():
        return 0
    cache = pd.read_csv(tool.CACHE)
    keep = cache[cache["source"] != "keyword"]
    if len(keep) < len(cache):
        keep.to_csv(tool.CACHE, index=False)
    return len(cache) - len(keep)


def clean(e) -> dict:
    """One Tool D evidence row as JSON. Keyword fallbacks are saved as 'not labeled yet'."""
    quote = "" if str(e.quote).strip().lower() == "nan" else str(e.quote).strip()
    row = {"citing_case": str(e.citing_case), "citing_name": str(e.citing_name), "citing_year": int(e.citing_year),
           "label": e.label, "confidence": float(e.confidence), "source": e.source, "quote": quote}
    if e.source == "keyword":
        row.update(label="", confidence=0.0, source="", quote="")
    return row


def covers_all(keys, dissents: dict) -> bool:
    """True when every dissent with a later reference has been run.

    A reference the AI couldn't label doesn't change this. influence.py already shows
    that one dissent as not fully checked, and it must not affect all the others.
    """
    return set(keys) <= set(dissents)


def save(results: dict) -> None:
    tmp = RESULTS.with_suffix(".tmp")
    tmp.write_text(json.dumps(results, ensure_ascii=False, separators=(",", ":")), encoding="utf-8")
    os.replace(tmp, RESULTS)          # the website never sees a half-written file


def main() -> None:
    ap = argparse.ArgumentParser()
    ap.add_argument("--limit", type=int, help="only this many dissents")
    ap.add_argument("--match", help="only dissents whose case name contains this text")
    a = ap.parse_args()
    if missing_opinions():
        raise SystemExit(f"Missing in {DATA}: {', '.join(missing_opinions())}. Nothing was changed.")
    if not model_ready():
        raise SystemExit(f"Ollama isn't running, or {OLLAMA_MODEL} isn't downloaded. Nothing was changed.")

    n = drop_keyword_rows()
    if n:
        print(f"Removed {n} keyword fallback rows from Tool D's cache so the AI can label them")

    refs = tool._passages().dropna(subset=["dissent_key"])
    all_keys = list(dict.fromkeys(refs["dissent_key"]))
    todo = refs[refs["cited_name"].str.contains(a.match, case=False, na=False, regex=False)] if a.match else refs
    keys = list(dict.fromkeys(todo["dissent_key"]))[: a.limit]

    old = load() or {}
    results = {"model": OLLAMA_MODEL, "made_on": str(date.today()), "complete": False,
               "dissents": {k: v for k, v in old.get("dissents", {}).items() if k in set(all_keys)}}
    start = time.time()
    for i, key in enumerate(keys, 1):
        d = tool.dissent_influence(key)
        results["dissents"][key] = [clean(e) for e in d.evidence]
        save(results)
        print(f"{i}/{len(keys)} {d.case_name} ({d.year}), {d.author}: "
              f"{[e.label + '/' + e.source for e in d.evidence]}  [{time.time() - start:.0f}s]", flush=True)
        if any(e.source == "keyword" for e in d.evidence):
            drop_keyword_rows()
            if not model_ready():
                raise SystemExit("Ollama stopped. Finished answers are saved; start Ollama and rerun.")

    rows = [e for v in results["dissents"].values() for e in v]
    results["complete"] = covers_all(all_keys, results["dissents"])
    save(results)
    print(f"\n{len(results['dissents'])} of {len(all_keys)} dissents, {len(rows)} references, "
          f"{sum(not e['label'] for e in rows)} not labeled yet -> {RESULTS}")
    print(pd.Series([e["label"] or "(not labeled yet)" for e in rows]).value_counts().to_string())


if __name__ == "__main__":
    main()
