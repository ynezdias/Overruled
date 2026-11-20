"""
Tool D for the agent: how later majorities treated a dissent, and its vindication score.

    from ml.treatment.tool import dissent_influence
    dissent_influence("cap_6172443#1", as_of="2020-12-31").to_dict()

Treatment for each later majority comes from, in order of trust:
  1. a human label (data_pipeline/labeling/labels_*.xlsx, majority vote)
  2. a cached classifier label (ml/outputs/treatment_cache.csv)
  3. the LLM classifier, run now (cached afterwards), or the keyword baseline
     if Ollama isn't running
Only majorities decided BEFORE as_of are used.
"""
from __future__ import annotations

from functools import lru_cache

import pandas as pd

from ml.config import DATA, OUT
from ml.schemas import DissentInfluence, TreatmentEvidence
from ml.treatment.classify import keyword_label, llm_label
from ml.treatment.evaluate import gold, human_labels
from ml.treatment.score import highest, vindication_score

CACHE = OUT / "treatment_cache.csv"


@lru_cache(maxsize=1)
def _passages() -> pd.DataFrame:
    """Every later-majority reference to a dissent: citation matches (step 3) + prose mentions (step 3b)."""
    lab = pd.read_csv(DATA / "dissent_labels.csv").set_index("opinion_key")
    h = pd.read_csv(DATA / "vindication_hits.csv")
    h = h[h["dissent_key"].notna() & (h["years_later"] >= 2)].drop_duplicates(["citing_case", "dissent_key"])
    h = h.assign(passage=h["context"], source="citation")
    p = pd.read_csv(DATA / "prose_mentions.csv")
    p = p[~p["also_in_citation_matches"]].assign(source="prose")
    cols = ["dissent_key", "dissent_author", "citing_case", "citing_name", "citing_year", "passage", "source"]
    both = pd.concat([h[cols], p[cols]], ignore_index=True)
    both["cited_name"] = both["dissent_key"].map(lab["case_name"])
    both["cited_year"] = both["dissent_key"].map(lab["year"])
    return both


@lru_cache(maxsize=1)
def _human() -> dict:
    """(citing_case, dissent_key) -> gold label, from the labeling sample."""
    from ml.config import LABELING
    g = gold(human_labels())
    if g.empty:
        return {}
    s = pd.read_csv(LABELING / "labeling_sample_v1.csv").set_index("id")
    return {(s.loc[i, "citing_case"], s.loc[i, "dissent_key"]): lab for i, lab in g.items() if i in s.index}


def _cache() -> pd.DataFrame:
    return pd.read_csv(CACHE) if CACHE.exists() else pd.DataFrame(
        columns=["citing_case", "dissent_key", "label", "confidence", "quote", "source"])


def dissent_influence(dissent_key: str, as_of: str = "2100-01-01", use_llm: bool = True) -> DissentInfluence:
    lab = pd.read_csv(DATA / "dissent_labels.csv").set_index("opinion_key")
    if dissent_key not in lab.index:
        raise KeyError(f"unknown dissent {dissent_key!r}")
    d = lab.loc[dissent_key]
    cutoff = int(str(as_of)[:4])
    rows = _passages()
    rows = rows[(rows["dissent_key"] == dissent_key) & (rows["citing_year"] < cutoff)]

    cache = _cache()
    new, evidence = [], []
    human = _human()
    for r in rows.to_dict("records"):
        key = (r["citing_case"], dissent_key)
        hit = cache[(cache["citing_case"] == key[0]) & (cache["dissent_key"] == key[1])]
        if key in human:
            res, src = {"label": human[key], "confidence": 1.0, "quote": ""}, "human"
        elif len(hit):
            res, src = hit.iloc[0].to_dict(), hit.iloc[0]["source"]
        else:
            res, src = (llm_label(r) if use_llm else {}), "llm"
            if not res.get("label"):
                res, src = keyword_label(str(r["passage"])), "keyword"
            new.append({"citing_case": key[0], "dissent_key": dissent_key, "label": res["label"],
                        "confidence": res["confidence"], "quote": res.get("quote", ""), "source": src})
        evidence.append(TreatmentEvidence(
            citing_case=r["citing_case"], citing_name=r["citing_name"], citing_year=int(r["citing_year"]),
            label=res["label"], confidence=float(res["confidence"]), source=src,
            quote=str(res.get("quote") or ""), passage=str(r["passage"])[:800]))
    if new:
        OUT.mkdir(parents=True, exist_ok=True)
        pd.concat([cache, pd.DataFrame(new)], ignore_index=True).to_csv(CACHE, index=False)

    used = [e for e in evidence if e.label != "not_about_this_dissent"]
    good_years = [e.citing_year for e in used if e.label in ("favorable", "relied_on", "adopted")]
    return DissentInfluence(
        dissent_key=dissent_key, case_name=str(d["case_name"]), year=int(d["year"]), author=str(d["author"]),
        as_of=str(as_of)[:10],
        vindication_score=vindication_score((e.label, e.confidence) for e in used),
        highest_treatment=highest(e.label for e in used),
        n_later_majorities=len({e.citing_case for e in used}),
        years_to_first_favorable=(min(good_years) - int(d["year"])) if good_years else None,
        evidence=sorted(evidence, key=lambda e: e.citing_year),
        dates_used=[f"majority opinions decided before {cutoff}"],
        caveats=["as_of is applied by year (opinion dates are year-level in the hits table)"])


if __name__ == "__main__":
    import json
    import sys
    key = sys.argv[1] if len(sys.argv) > 1 else None
    if key is None:   # Bowers v. Hardwick, Stevens dissent
        lab = pd.read_csv(DATA / "dissent_labels.csv")
        b = lab[lab["case_name"].str.startswith("Bowers v. Hardwick", na=False) & (lab["author"] == "Stevens")]
        key = b["opinion_key"].iloc[0]
    print(json.dumps(dissent_influence(key).to_dict(), indent=2, default=str))
