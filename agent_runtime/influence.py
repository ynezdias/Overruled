"""
Connects Tool D (how later majorities treated a dissent) to the agent and website.

Tool D can take many seconds per passage, so precompute.py runs it ahead of time
and saves the answers to data_pipeline/data/treatments.json. This file only reads
those answers. It never calls a model.

What it will not show:
  - keyword fallback labels (precompute.py saves those rows as "not labeled yet")
  - AI labels whose quote was not found in the opinion (confidence 0)
  - anything from the as_of year or later (opinions are dated by year here)
"""
from __future__ import annotations

import json
from pathlib import Path

from ml.config import DATA
from ml.treatment.score import RANK, highest

RESULTS = DATA / "treatments.json"


def cutoff_year(as_of: str | None) -> int | None:
    """'1990-01-01' -> 1990, meaning only years BEFORE 1990 are visible. None = no limit."""
    return int(str(as_of)[:4]) if as_of else None


def load(path: Path | None = None) -> dict | None:
    """The saved Tool D answers, or None if precompute.py has not been run."""
    path = path or RESULTS
    return json.loads(path.read_text(encoding="utf-8")) if path.exists() else None


def is_supported(e: dict) -> bool:
    """A human label, or an AI label whose quote was found in the opinion."""
    if e["label"] not in RANK:
        return False
    return e["source"] == "human" or (e["source"] == "llm" and e["confidence"] > 0 and bool(e["quote"]))


def influence(key: str, as_of: str | None = None, results: dict | None = None) -> dict:
    """How later majorities treated one dissent, using only what was known before as_of.

    status:
      treated       at least one supported label; `label` is the strongest one
      unclear       there are references, but none has a supported label
      none_found    our data has no later reference that is about this dissent
      not_ready     Tool D has not finished this dissent yet
    """
    out = {"key": key, "as_of": as_of, "status": "not_ready", "label": None, "citing_name": None,
           "citing_year": None, "quote": "", "source": None, "evidence": [], "n_pending": 0, "n_unsupported": 0}
    if results is None:
        return out
    cut = cutoff_year(as_of)
    rows = [e for e in results["dissents"].get(key, []) if cut is None or e["citing_year"] < cut]
    pending = [e for e in rows if not e["label"]]
    about = [e for e in rows if e["label"] and e["label"] != "not_about_this_dissent"]
    good = sorted((e for e in about if is_supported(e)), key=lambda e: e["citing_year"])
    out.update(evidence=good, n_pending=len(pending), n_unsupported=len(about) - len(good))

    if good:
        best = highest(e["label"] for e in good)
        first = next(e for e in good if e["label"] == best)      # earliest case with the strongest label
        out.update(status="treated", label=best, citing_name=first["citing_name"],
                   citing_year=first["citing_year"], quote=first["quote"], source=first["source"])
    elif pending or (key not in results["dissents"] and not results.get("complete")):
        out["status"] = "not_ready"
    elif about:
        out["status"] = "unclear"
    else:
        out["status"] = "none_found"
    return out
