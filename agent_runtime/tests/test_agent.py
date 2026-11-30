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


def test_model_only_sees_the_quotes(monkeypatch):
    prompts, _ = explain_with(monkeypatch, '{"1": "Was the notice late?"}', described=["a#1"])
    assert json.loads(prompts[0].split("Quotes (JSON): ")[1]) == {"1": "Whether the notice was late."}
    for hidden in ("SECRET QUESTION", "Later v.", "Rejected v. State"):
        assert hidden not in prompts[0]


def test_code_names_the_case_for_each_quote(monkeypatch):
    _, summary = explain_with(monkeypatch, '{"1": "Second.", "9": "EXTRA", "2": "First."}', described=["a#1", "b#1"])
    assert summary.splitlines()[:2] == [
        "Rejected v. State (1970), a line from the majority opinion, in plain words: Second.",
        "Prose v. State (1975), a line from the majority opinion, in plain words: First."]
    assert "EXTRA" not in summary


def test_bad_model_replies_fall_back_to_the_data(monkeypatch):
    for bad in ("not json", "[]", "{}", '{"1": 5}', '{"1": " "}', ""):
        _, summary = explain_with(monkeypatch, bad, described=["a#1"])
        assert summary.startswith("The closest past dissents are"), bad


def test_model_is_not_called_without_case_descriptions(monkeypatch):
    prompts, summary = explain_with(monkeypatch, "made up")
    assert prompts == [] and "made up" not in summary


def test_treatment_sentences_do_not_depend_on_the_model(monkeypatch):
    for reply in ('{"1": "About notice."}', ""):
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


def test_date_filter_hides_the_future_everywhere():
    def run(as_of):
        return web.post("/api/ask", json={"text": "jeopardy", "as_of": as_of}).json()
    out = run("1980-06-01")                       # only years before 1980
    assert [h["key"] for h in out["hits"]] == ["a#1", "b#1"]        # c#1 was written in 1990
    a = out["hits"][0]
    assert (a["vindicated"], a["first_cited"], a["years_to_vindication"], a["n_majority_cites"]) == (False, None, None, 0)
    assert all(h["treatment"]["status"] == "none_found" for h in out["hits"])
    assert out["stats"]["n_vindicated"] == 0 and out["stats"]["base_rate_pre2000"] is None
    assert "known before 1980" in out["summary"]
    for future in ("Later v. One", "Later v. Two", "Quiet v. State"):
        assert future not in json.dumps(out)
    assert run("1981-01-01")["hits"][0]["treatment"]["label"] == "cited_to_reject"
    assert len(run(None)["hits"]) == 3


def test_changing_the_future_does_not_change_past_results(monkeypatch):
    before = graph.run("jeopardy", "1980-01-01")
    changed = [{**d, "v": 1, "f": 2010, "g": 2010 - d["y"], "n": 9} for d in graph.search_dissents.__globals__["DOCS"]]
    monkeypatch.setitem(graph.search_dissents.__globals__, "DOCS", changed)
    monkeypatch.setattr("data_tools.load", lambda: {"complete": True, "dissents": {
        "a#1": [{"citing_case": "x", "citing_name": "Future", "citing_year": 2010, "label": "adopted",
                 "confidence": 1.0, "source": "llm", "quote": "q"}]}})
    assert graph.run("jeopardy", "1980-01-01") == before


def test_words_match_whole_words():
    from data_tools import plain_terms
    def has(text, term):
        return term in plain_terms(text)
    for text, wrong in [("Can Medicare deny payment?", "fourth amendment"), ("Is this executive order valid?", "death penalty"),
                        ("Is there a capital gains tax?", "death penalty"), ("The Fourteenth Amendment", "juvenile"),
                        ("A personal injury claim", "jury trial"), ("Is the research valid?", "fourth amendment")]:
        assert not has(text, wrong), text
    for text, right in [("Can police search my cars?", "fourth amendment"), ("my cellphone", "fourth amendment"),
                        ("Can a teenager be executed?", "death penalty"), ("Can a teenager be executed?", "juvenile"),
                        ("capital punishment", "death penalty"), ("Can I be tried twice?", "double jeopardy"),
                        ("A jury must agree", "jury trial"), ("video games", "first amendment")]:
        assert has(text, right), text
