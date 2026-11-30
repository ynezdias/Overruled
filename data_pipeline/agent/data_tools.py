"""
The agent's tools. Everything here works on OUR data only:
  data/search_index.json  - every dissent 1955-2020 with its key terms + a short excerpt
  data/explorer_data.json - the dissents later cited by a majority, with the quotes
  data/treatments.json    - Tool D's answers, made ahead of time by agent_runtime/precompute.py

No model is called in this file. The treatment labels are Tool D's: most come from a
model, so anything that shows them must say so (see each label's `source`).
"""
import json
import re
import sys
from collections import Counter
from pathlib import Path
from statistics import median

ROOT = Path(__file__).resolve().parents[2]      # repo root, so `ml` and `agent_runtime` can be imported
if str(ROOT) not in sys.path:
    sys.path.append(str(ROOT))

from agent_runtime.influence import cutoff_year, influence, load  # noqa: E402
from ml.config import DATA  # noqa: E402

_index = json.loads((DATA / "search_index.json").read_text(encoding="utf-8"))
IDF = _index["idf"]
DOCS = _index["docs"]          # k=id, c=case, y=year, a=author, v=vindicated, g=gap, f=first cited, n=#cites, t=terms, x=excerpt
QUOTES = {v["id"]: v for v in json.loads((DATA / "explorer_data.json").read_text(encoding="utf-8"))["vind"]}
_ci = DATA / "case_info.json"      # {case_id: {"q": question decided, "h": holding}} quoted from majority opinions
CASE_INFO = json.loads(_ci.read_text(encoding="utf-8")) if _ci.exists() else {}

_old = [d for d in DOCS if d["y"] < 2000]
BASE_RATE = sum(d["v"] for d in _old) / len(_old)   # share of pre-2000 dissents later cited by a majority

STOP = set("""a an the and or but if of to in on at by for with from is are was were be been can could would should will
do does did my me i we our you your they them it its that this these those what which who when where how why about into
than then there here not no yes any some all just also get got have has had make made both same someone something""".split())

# everyday words -> the terms courts use (used when the model is not available)
LEGAL = [
    (r"same crime|twice|again for|second prosecution|both prosecute|tried again", ["double jeopardy", "jeopardy", "separate sovereigns", "successive prosecution", "same offense"]),
    (r"warrants?\b|warrantless|search(?:es|ed|ing)?\b|police|(?:tele|cell|smart)?phones?\b|homes?\b|cars?\b|privacy", ["fourth amendment", "probable cause", "unreasonable searches", "warrantless search", "exclusionary rule", "expectation privacy"]),
    (r"death penalty|execut(?:ed?|ions?|ing)\b|capital (?:punishment|crimes?|murder|offenses?|cases?|sentenc)", ["death penalty", "capital punishment", "cruel unusual", "eighth amendment", "death sentence"]),
    (r"teen(?:s|aged?|agers?)?\b|juvenile|under 18|under eighteen|youth", ["juvenile", "juveniles", "juvenile offenders", "minors", "under 18", "youth"]),
    (r"cruel|punish|sentence|prison", ["cruel unusual", "eighth amendment", "punishment", "sentencing"]),
    (r"races?\b|racial|racis[mt]|minority|minorities|affirmative action|diversity", ["equal protection", "racial classifications", "strict scrutiny", "affirmative action", "race-conscious"]),
    (r"jury|unanimous|verdict", ["jury trial", "unanimous verdict", "sixth amendment", "unanimity"]),
    (r"lawyers?\b|attorneys?\b|counsel\b", ["right counsel", "sixth amendment", "assistance counsel"]),
    (r"speech|protest|press\b|newspaper|flags?\b|offensive|video games?\b", ["first amendment", "free speech", "freedom speech", "content-based"]),
    (r"religio|church|prayer|god\b", ["establishment clause", "free exercise", "religion"]),
    (r"votes?\b|voters?\b|voting|elections?\b|districts?\b", ["voting rights", "apportionment", "equal protection", "political question"]),
    (r"guns?\b|firearm|weapon", ["second amendment", "firearms", "bear arms"]),
    (r"abortion|pregnan", ["abortion", "privacy", "due process"]),
    (r"marri|gay\b|same-sex", ["marriage", "due process", "equal protection", "fundamental right"]),
    (r"silent|confess|interrogat|miranda", ["self-incrimination", "miranda", "custodial interrogation", "fifth amendment"]),
    (r"immigra|deport|aliens?\b", ["deportation", "aliens", "immigration", "removal"]),
    (r"employ|fired\b|jobs?\b|workplace|discriminat", ["title vii", "employment discrimination", "discrimination"]),
    (r"agency|regulat|deference", ["agency interpretation", "deference", "administrative", "statutory interpretation"]),
]
LEGAL_TERMS = {t for _, ts in LEGAL for t in ts}


def plain_terms(text: str) -> list[str]:
    """Search terms from the user's own words, plus legal terms for common everyday phrases."""
    low = text.lower()
    words = [w for w in re.findall(r"[a-z][a-z'-]{2,}", low) if w not in STOP]
    pairs = [a + " " + b for a, b in zip(words, words[1:])]
    extra = [t for pat, ts in LEGAL if re.search(rf"\b(?:{pat})", low) for t in ts]   # \b: "car" must not match "Medicare"
    return list(dict.fromkeys(extra + words + pairs))


def search_dissents(terms: list[str], top_n: int = 20, as_of: str | None = None) -> list[dict]:
    """Tool: find the past dissents most similar to a set of legal terms (TF-IDF overlap).

    With as_of, only dissents from before that year are searched, and citations from
    that year or later are hidden. Known limits: word weights (IDF) and each dissent's
    key terms were computed from all years, and the language model itself knows later law.
    """
    cut = cutoff_year(as_of)
    q: dict[str, float] = {}
    for t in terms:
        t = re.sub(r"[^a-z' -]", "", str(t).lower()).strip()
        if not t:
            continue
        q[t] = max(q.get(t, 0), 2.2 if t in LEGAL_TERMS else 1.6)          # the phrase itself counts most
        for w in t.split():
            if len(w) > 3 and w not in STOP:
                q[w] = max(q.get(w, 0), 0.6)
    scored = []
    for d in DOCS:
        if cut is not None and d["y"] >= cut:
            continue
        hit = [k for k in q if k in d["t"]]
        if hit:
            s = sum(d["t"][k] * IDF.get(k, 1) * q[k] for k in hit)
            scored.append((s, d, hit))
    scored.sort(key=lambda x: -x[0])

    def cites(d):
        known = bool(d["v"]) and (cut is None or d["f"] < cut)
        # the total has no dates, so with a date filter it can't be split into before and after
        n = d["n"] if cut is None else (None if known else 0)
        return {"vindicated": known, "years_to_vindication": d["g"] if known else None,
                "first_cited": d["f"] if known else None, "n_majority_cites": n}

    return [{"key": d["k"], "case": d["c"], "year": d["y"], "author": d["a"], **cites(d),
             "matched_terms": hit[:8], "score": round(s, 2),
             "question": CASE_INFO.get(d["k"].split("#")[0], {}).get("q", ""),
             "holding": CASE_INFO.get(d["k"].split("#")[0], {}).get("h", ""),
             "dissent_excerpt": d["x"]} for s, d, hit in scored[:top_n]]


def vindication_stats(hits: list[dict], as_of: str | None = None) -> dict:
    """Tool: how often dissents like these were later cited by a majority, and how long it took."""
    won = [h for h in hits if h["vindicated"]]
    gaps = [h["years_to_vindication"] for h in won if h["years_to_vindication"] is not None]
    old = [h for h in hits if h["year"] < 2000]
    return {
        "n_similar": len(hits),
        "n_vindicated": len(won),
        "rate": round(len(won) / len(hits), 3) if hits else 0.0,
        "rate_pre2000_similar": round(sum(h["vindicated"] for h in old) / len(old), 3) if old else None,
        "base_rate_pre2000": round(BASE_RATE, 3) if as_of is None else None,   # uses all years
        "median_years_to_vindication": median(gaps) if gaps else None,
        "vindicated_examples": [
            {"case": h["case"], "year": h["year"], "author": h["author"], "years_later": h["years_to_vindication"],
             "cited_in": (QUOTES.get(h["key"], {}).get("cites") or [{}])[0].get("case")}
            for h in sorted(won, key=lambda h: h["years_to_vindication"] or 99)[:4]
        ],
    }


def add_treatments(hits: list[dict], as_of: str | None = None) -> list[dict]:
    """Tool D: add how later majorities treated each dissent (label, quote, later case)."""
    results = load()
    return [{**h, "treatment": influence(h["key"], as_of, results)} for h in hits]


def treatment_stats(hits: list[dict]) -> dict:
    """Tool: how many of these dissents have each treatment as their strongest one."""
    t = [h["treatment"] for h in hits]
    status = Counter(x["status"] for x in t)
    return {
        "n_similar": len(t),
        "by_label": dict(Counter(x["label"] for x in t if x["status"] == "treated")),
        "n_none_found": status["none_found"],
        "n_unclear": status["unclear"],
        "n_not_ready": status["not_ready"],
    }
