"""The agent and server use Tool D's labels (made-up data, no model)."""
import json

import graph
import server
from fastapi.testclient import TestClient

web = TestClient(server.app)


def ask():
    r = web.post("/api/ask", json={"text": "jeopardy"})
    assert r.status_code == 200
    return r.json()


def test_every_hit_has_a_treatment():
    out = ask()
    got = {h["key"]: (h["treatment"]["status"], h["treatment"]["label"]) for h in out["hits"]}
    assert got == {"a#1": ("treated", "cited_to_reject"), "b#1": ("treated", "adopted"), "c#1": ("none_found", None)}
    assert out["treatment_stats"]["by_label"] == {"cited_to_reject": 1, "adopted": 1}
    assert out["model_used"] is False


def test_adoption_found_only_in_prose_is_included():
    """Like Bowers -> Lawrence: there's no formal citation, but Tool D found the adoption."""
    hit = next(h for h in ask()["hits"] if h["key"] == "b#1")
    assert hit["vindicated"] is False
    assert (hit["treatment"]["label"], hit["treatment"]["citing_name"]) == ("adopted", "Later v. Two")


def test_summary_keeps_rejected_and_adopted_apart():
    text = ask()["summary"]
    assert "1 adopted" in text and "1 cited only to reject it" in text
    assert "A citation is not agreement" in text and "AI-made" in text


def test_influence_endpoint_uses_the_date():
    def label(**body):
        return web.post("/api/influence", json={"key": "b#1", **body}).json()["label"]
    assert label() == "adopted"
    assert label(as_of="2003-06-01") is None
    assert label(as_of="2004-01-01") == "adopted"
    assert web.post("/api/influence", json={"key": "b#1", "as_of": "not a date"}).status_code == 422


def explain_with(monkeypatch, reply, described=()):
    """Run the last steps with a fake model. Returns the prompts it got and the final summary."""
    prompts = []
    monkeypatch.setattr(graph, "ask_model", lambda prompt, **kw: prompts.append(prompt) or reply)
    hits = graph.search_dissents(["jeopardy"])
    for h in hits:
        if h["key"] in described:
            h["question"] = "Whether the notice was late."
    state = {"issue": "SECRET QUESTION", "model_used": True, "steps": [], "hits": hits}
    for step in (graph.check_treatment, graph.check_vindication, graph.explain):
        state.update(step(state))
    return prompts, state["summary"]


def test_model_never_sees_treatments_or_the_question(monkeypatch):
    prompts, _ = explain_with(monkeypatch, "About notice.", described=["a#1"])
    facts = json.loads(prompts[0].split("Facts (JSON): ")[1])
    assert facts == [{"case": "Rejected v. State", "year": 1970,
                      "question_the_court_decided": "Whether the notice was late."}]
    assert "SECRET QUESTION" not in prompts[0] and "Later v." not in prompts[0]


def test_model_is_not_called_without_case_descriptions(monkeypatch):
    prompts, summary = explain_with(monkeypatch, "made up")
    assert prompts == [] and "made up" not in summary


def test_treatment_sentences_do_not_depend_on_the_model(monkeypatch):
    for reply in ("About notice.", ""):
        _, summary = explain_with(monkeypatch, reply, described=["a#1"])
        assert "Rejected v. State (1970): cited only to reject it, in Later v. One (1980; AI label)." in summary
        assert "Prose v. State (1975): adopted, in Later v. Two (2003; AI label)." in summary
        assert "Quiet v. State (1990): no later reference found in our data." in summary


def test_missing_answers_are_reported_as_not_checked(monkeypatch):
    monkeypatch.setattr("data_tools.load", lambda: None)
    out = ask()
    assert out["treatment_stats"]["n_not_ready"] == 3
    assert "3 of the 3 haven't been fully checked yet" in out["summary"]
    assert "found no later majority treatment" not in out["summary"]


def test_no_hits_still_works():
    r = web.post("/api/ask", json={"text": "zzzz"}).json()
    assert r["hits"] == [] and r["summary"]
