"""
The Overruled, Eventually agent, as a LangGraph graph:

    read_case  ->  search  ->  check_vindication  ->  explain

- read_case / explain use an open-source model running in Ollama (default: qwen2.5:7b).
- search / check_vindication are our data tools (data_tools.py). The model never makes up cases or numbers.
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

from data_tools import plain_terms, search_dissents, vindication_stats

OLLAMA_URL = os.environ.get("OLLAMA_URL", "http://localhost:11434").rstrip("/")
OLLAMA_MODEL = os.environ.get("OLLAMA_MODEL", "qwen2.5:7b")


class State(TypedDict, total=False):
    question: str
    issue: str
    area: str
    terms: list[str]
    hits: list[dict]
    stats: dict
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
    hits = search_dissents(state["terms"])
    return {"hits": hits, "steps": state["steps"] + [f"Searched 6,366 past dissents: {len(hits)} similar"]}


def check_vindication(state: State) -> State:
    stats = vindication_stats(state["hits"])
    return {"stats": stats,
            "steps": state["steps"] + [f"{stats['n_vindicated']} of {stats['n_similar']} were later cited by a majority"]}


def _plain_summary(state: State) -> str:
    s, hits = state["stats"], state["hits"]
    if not hits:
        return "None of the dissents in our data match this. Try describing the case with the words a court would use."
    names = list(dict.fromkeys(f"{h['case']} ({h['year']})" for h in hits))[:3]
    text = (f"The closest past dissents are {', '.join(names)}. Of the {s['n_similar']} most similar, "
            f"{s['n_vindicated']} were later cited by a majority ({round(s['rate'] * 100)}%), compared with "
            f"{round(s['base_rate_pre2000'] * 100, 1)}% of all dissents written before 2000.")
    if s["vindicated_examples"]:
        e = s["vindicated_examples"][0]
        text += f" The fastest: Justice {e['author']} in {e['case']}, cited {e['years_later']} years later."
    return text


def explain(state: State) -> State:
    base = _plain_summary(state)
    if not state.get("model_used") or not state["hits"]:
        return {"summary": base, "steps": state["steps"] + ["Wrote a summary from the numbers"]}
    facts = {"user_question": state["issue"],
             "share_of_similar_dissents_later_cited": f"{state['stats']['n_vindicated']} of {state['stats']['n_similar']}",
             "usual_share_before_2000": f"{round(state['stats']['base_rate_pre2000'] * 100, 1)}%",
             "closest_cases": [{"case": h["case"], "year": h["year"],
                                "question_the_court_decided": h["question"] or "(not available)",
                                "what_the_court_held": h["holding"] or "(not available)",
                                "dissent_by": "Justice " + h["author"],
                                "dissent_later_cited_by_a_majority": h["vindicated"]} for h in state["hits"][:4]]}
    prompt = f"""You explain Supreme Court search results to a non-lawyer.
Write 3 short sentences using ONLY the facts below.
Rules:
- Describe a case only with its "question_the_court_decided" or "what_the_court_held" text. If both say "(not available)", only name the case.
- Never say what a court "usually" does, never generalize, never guess an outcome that is not written in the facts.
- Do not predict who will win any case.

Facts (JSON): {json.dumps(facts)}"""
    try:
        text = ask_model(prompt).strip()
        return {"summary": text or base, "steps": state["steps"] + [f"Explained the results with {OLLAMA_MODEL}"]}
    except Exception:
        return {"summary": base, "steps": state["steps"] + ["Wrote a summary from the numbers"]}


# ---------------- graph ----------------

def build():
    g = StateGraph(State)
    g.add_node("read_case", read_case)
    g.add_node("search", search)
    g.add_node("check_vindication", check_vindication)
    g.add_node("explain", explain)
    g.set_entry_point("read_case")
    g.add_edge("read_case", "search")
    g.add_edge("search", "check_vindication")
    g.add_edge("check_vindication", "explain")
    g.add_edge("explain", END)
    return g.compile()


AGENT = build()


def run(question: str) -> dict:
    return AGENT.invoke({"question": question})


if __name__ == "__main__":
    import sys
    out = run(" ".join(sys.argv[1:]) or "Can a state ban selling violent video games to kids?")
    print("\n".join("  - " + s for s in out["steps"]))
    print("\nIssue:", out["issue"])
    print("Top matches:")
    for h in out["hits"][:8]:
        print(f"  {h['case']} ({h['year']}), {h['author']}  {'CITED ' + str(h['years_to_vindication']) + 'y later' if h['vindicated'] else ''}")
    print("\n" + out["summary"])
