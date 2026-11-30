"""
The Overruled, Eventually agent, as a LangGraph graph:

    read_case  ->  search  ->  check_treatment  ->  check_vindication  ->  explain

- read_case / explain (rewording quotes only) use an open-source model running in Ollama (default: qwen2.5:7b).
- search / check_vindication are our data tools (data_tools.py).
- check_treatment adds Tool D's saved labels (cited, rejected, relied on, adopted...). Most are AI-made.
- If Ollama isn't running, the agent still works: it matches the user's words and writes a plain summary.

Settings (environment variables):
    OLLAMA_URL    default http://localhost:11434
    OLLAMA_MODEL  default qwen2.5:7b   (any instruct model works, e.g. llama3.1:8b)
"""
import json
import os
from typing import Any, TypedDict

import requests
from langgraph.graph import END, StateGraph

from data_tools import add_treatments, plain_terms, search_dissents, treatment_stats, vindication_stats

OLLAMA_URL = os.environ.get("OLLAMA_URL", "http://localhost:11434").rstrip("/")
OLLAMA_MODEL = os.environ.get("OLLAMA_MODEL", "qwen2.5:7b")


class State(TypedDict, total=False):
    question: str
    as_of: str | None      # only use what was known before this date's year (None = all years)
    issue: str
    area: str
    terms: list[str]
    hits: list[dict]
    stats: dict
    treatment_stats: dict
    explanation: str
    summary: str
    model_used: bool
    steps: list[str]


def ask_model(prompt: str, want_json: bool = False, timeout: int = 120) -> str:
    """One call to the local model through Ollama's chat API."""
    body: dict[str, Any] = {"model": OLLAMA_MODEL, "stream": False,
                            "messages": [{"role": "user", "content": prompt}],
                            "options": {"temperature": 0.2}}
    if want_json:
        body["format"] = "json"
    r = requests.post(f"{OLLAMA_URL}/api/chat", json=body, timeout=timeout)
    r.raise_for_status()
    return r.json()["message"]["content"]


def model_available() -> bool:
    try:
        tags = requests.get(f"{OLLAMA_URL}/api/tags", timeout=3).json().get("models", [])
        return any(m.get("name", "").split(":")[0] == OLLAMA_MODEL.split(":")[0] for m in tags)
    except Exception:
        return False


# ---------------- nodes ----------------

def read_case(state: State) -> State:
    q = state["question"]
    prompt = f"""You help search a database of U.S. Supreme Court dissenting opinions (1955-2020).
A person described a legal question. Do NOT predict an outcome.
Reply with only a JSON object:
{{"issue": "<the legal question in plain words, max 14 words>",
  "area": "<area of law, 2-4 words>",
  "terms": [<16-24 lowercase words or two-word phrases that Supreme Court opinions on this exact issue use, e.g. "double jeopardy", "separate sovereigns">]}}

Description: \"\"\"{q[:2000]}\"\"\""""
    try:
        out = json.loads(ask_model(prompt, want_json=True))
        terms = [str(t).lower().strip() for t in out.get("terms", []) if str(t).strip()]
        if not terms:
            raise ValueError("no terms")
        # keep the user's own words too, so nothing they said is lost
        terms = list(dict.fromkeys(terms + plain_terms(q)))
        return {"issue": str(out.get("issue") or q), "area": str(out.get("area") or ""), "terms": terms,
                "model_used": True, "steps": [f"Read the case with {OLLAMA_MODEL}: {out.get('area') or 'legal question'}"]}
    except Exception as e:
        return {"issue": q, "area": "", "terms": plain_terms(q), "model_used": False,
                "steps": [f"Model not available ({type(e).__name__}); matched your own words"]}


def search(state: State) -> State:
    as_of = state.get("as_of")
    hits = search_dissents(state["terms"], as_of=as_of)
    when = f" from before {as_of[:4]}" if as_of else ""
    return {"hits": hits, "steps": state["steps"] + [f"Searched past dissents{when}: {len(hits)} similar"]}


# strongest first, in plain words
PLAIN = [("adopted", "adopted"), ("relied_on", "relied on"), ("favorable", "mentioned favorably"),
         ("cited", "only cited"), ("cited_to_reject", "cited only to reject it")]


def check_treatment(state: State) -> State:
    hits = add_treatments(state["hits"], state.get("as_of"))
    ts = treatment_stats(hits)
    found = sum(ts["by_label"].values())
    step = f"Checked how later majorities treated them: {found} of {ts['n_similar']} have a supported label"
    if ts["n_not_ready"]:
        step += f" ({ts['n_not_ready']} not checked yet)"
    return {"hits": hits, "treatment_stats": ts, "steps": state["steps"] + [step]}


def check_vindication(state: State) -> State:
    stats = vindication_stats(state["hits"], state.get("as_of"))
    return {"stats": stats,
            "steps": state["steps"] + [f"{stats['n_vindicated']} of {stats['n_similar']} were later cited by a majority"]}


def _plain_summary(state: State) -> str:
    s, hits = state["stats"], state["hits"]
    if not hits:
        return "None of the dissents in our data match this. Try describing the case with the words a court would use."
    names = list(dict.fromkeys(f"{h['case']} ({h['year']})" for h in hits))[:3]
    text = f"Using only what was known before {state['as_of'][:4]}: " if state.get("as_of") else ""
    text += f"The closest past dissents are {', '.join(names)}."
    ts = state["treatment_stats"]
    parts = [f"{ts['by_label'][k]} {words}" for k, words in PLAIN if ts["by_label"].get(k)]
    if parts:
        text += (f" By the strongest treatment we found for each of the {ts['n_similar']} most similar: "
                 f"{', '.join(parts)}. Most of these labels are AI-made, so check the quotes.")
    if ts["n_not_ready"]:
        text += f" {ts['n_not_ready']} of the {ts['n_similar']} haven't been fully checked yet."
    elif not parts:
        text += " We found no later majority treatment with a supported label."
    text += (f" Separately, formal citations by later majorities: {s['n_vindicated']} of {s['n_similar']}. "
             "A citation is not agreement.")
    return text


def _treatment_sentence(h: dict) -> str:
    """How one dissent was treated. Written by code, so the model can't change a label."""
    t = h["treatment"]
    who = f"Justice {h['author']}'s" if h["author"] else "The"
    start = f"{who} dissent in {h['case']} ({h['year']})"
    if t["status"] == "treated":
        by = "labeled by people" if t["source"] == "human" else "AI label"
        return f"{start}: {dict(PLAIN)[t['label']]}, in {t['citing_name']} ({t['citing_year']}; {by})."
    return start + {"none_found": ": no later reference found in our data.",
                    "unclear": ": referred to later, but how it was treated is unclear.",
                    "not_ready": ": not fully checked yet."}[t["status"]]


def explain(state: State) -> State:
    """The model only rewords lines quoted from majority opinions.

    Code adds each case name and writes everything about treatment, so the model can't
    mix up cases or change a label. The quoted lines are picked by simple rules
    (export_case_info.py) and may not be a case's main point, so we never say they are.
    """
    base = _plain_summary(state)
    if not state["hits"]:
        return {"summary": base, "steps": state["steps"] + ["No matching dissents to explain"]}
    top = state["hits"][:4]
    base += " " + " ".join(_treatment_sentence(h) for h in top)
    # The user's question and the case names are left out on purpose, so the model can't use them to make things up.
    quotes = {}
    for h in top:
        quote = h["holding"] or h["question"]
        if quote:
            quotes.setdefault(h["key"].split("#")[0], (f"{h['case']} ({h['year']})", quote))   # once per case
    without = {"summary": base, "steps": state["steps"] + ["Wrote a summary from the data, without the model"]}
    if not state.get("model_used") or not quotes:
        return without
    numbered = {str(n): v for n, v in enumerate(quotes.values(), 1)}
    prompt = f"""Reword each quote from a U.S. Supreme Court opinion in plain words for a non-lawyer.
Reply with only a JSON object that has the same keys. Each value is one short sentence.
Use ONLY the words in that quote. Do not add facts, case names or outcomes, and do not say the quote is the main point of a case.

Quotes (JSON): {json.dumps({n: quote for n, (_, quote) in numbered.items()})}"""
    try:
        out = json.loads(ask_model(prompt, want_json=True))
        lines = [f"{name}, a line from the majority opinion, in plain words: {out[n].strip()}"
                 for n, (name, _) in numbered.items() if isinstance(out.get(n), str) and out[n].strip()]
    except Exception:
        return without
    if not lines:
        return without
    text = "\n".join(lines)
    return {"explanation": text, "summary": f"{text}\n\n{base}",
            "steps": state["steps"] + [f"{OLLAMA_MODEL} reworded the quotes; the treatment results come straight from Tool D"]}


# ---------------- graph ----------------

def build():
    g = StateGraph(State)
    g.add_node("read_case", read_case)
    g.add_node("search", search)
    g.add_node("check_treatment", check_treatment)
    g.add_node("check_vindication", check_vindication)
    g.add_node("explain", explain)
    g.set_entry_point("read_case")
    g.add_edge("read_case", "search")
    g.add_edge("search", "check_treatment")
    g.add_edge("check_treatment", "check_vindication")
    g.add_edge("check_vindication", "explain")
    g.add_edge("explain", END)
    return g.compile()


AGENT = build()


def run(question: str, as_of: str | None = None) -> dict:
    return AGENT.invoke({"question": question, "as_of": as_of})


if __name__ == "__main__":
    import sys
    out = run(" ".join(sys.argv[1:]) or "Can a state ban selling violent video games to kids?")
    print("\n".join("  - " + s for s in out["steps"]))
    print("\nIssue:", out["issue"])
    print("Top matches:")
    for h in out["hits"][:8]:
        print(f"  {h['case']} ({h['year']}), {h['author']}  {'CITED ' + str(h['years_to_vindication']) + 'y later' if h['vindicated'] else ''}")
    print("\n" + out["summary"])
