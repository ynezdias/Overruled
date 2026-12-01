"""Tests for the Tool D connection. They use made-up rows, so they need no data and no model.

    data_pipeline/.venv/bin/python -m pytest agent_runtime/tests -q
"""
import pandas as pd

from agent_runtime import precompute
from agent_runtime.influence import influence
from ml.schemas import TreatmentEvidence


def row(year, label, source="llm", conf=1.0, quote="some words"):
    return {"citing_case": f"c{year}", "citing_name": f"Case {year}", "citing_year": year,
            "label": label, "confidence": conf, "source": source, "quote": quote}


def results(*rows, complete=True):
    return {"complete": complete, "dissents": {"d#1": list(rows)}}


def test_future_treatment_is_hidden():
    r = results(row(1990, "cited"), row(2003, "adopted"))
    before = influence("d#1", "2003-01-01", r)
    assert before["label"] == "cited"
    assert "2003" not in str(before["evidence"])
    assert influence("d#1", "2003-12-31", r)["label"] == "cited"       # year-level: the whole year is hidden
    assert influence("d#1", "2004-01-01", r)["label"] == "adopted"


def test_future_rows_do_not_change_the_answer_or_the_counts():
    past = [row(1990, "favorable")]
    future = [row(2005, "adopted"), row(2006, "", source="", conf=0, quote=""), row(2007, "relied_on", conf=0)]
    assert influence("d#1", "2000-01-01", results(*past)) == influence("d#1", "2000-01-01", results(*past, *future))


def test_rejection_is_never_shown_as_agreement():
    assert influence("d#1", None, results(row(1990, "cited_to_reject")))["label"] == "cited_to_reject"


def test_ai_label_without_a_matching_quote_is_not_shown():
    for bad in (row(1990, "adopted", conf=0.0), row(1990, "adopted", quote="")):
        out = influence("d#1", None, results(bad))
        assert (out["status"], out["label"], out["evidence"], out["n_unsupported"]) == ("unclear", None, [], 1)


def test_human_label_needs_no_quote():
    assert influence("d#1", None, results(row(1990, "relied_on", source="human", quote="")))["label"] == "relied_on"


def test_wrong_match_is_ignored():
    assert influence("d#1", None, results(row(1990, "not_about_this_dissent")))["status"] == "none_found"


def test_missing_answers_are_not_reported_as_no_references():
    assert influence("d#1", None, None)["status"] == "not_ready"
    assert influence("other#1", None, results(complete=False))["status"] == "not_ready"
    assert influence("other#1", None, results(complete=True))["status"] == "none_found"
    assert influence("d#1", None, results(row(1990, "", source="", conf=0, quote="")))["status"] == "not_ready"


def test_earliest_case_with_the_strongest_label_is_shown():
    out = influence("d#1", None, results(row(2001, "adopted"), row(1995, "adopted"), row(1980, "cited")))
    assert (out["label"], out["citing_year"]) == ("adopted", 1995)


def evidence(source, quote):
    return TreatmentEvidence("c", "Case", 1990, "adopted", 0.5, source, quote, "passage")


def test_keyword_fallback_is_saved_as_not_labeled():
    assert precompute.clean(evidence("keyword", "overruled"))["label"] == ""


def test_nan_quote_becomes_blank():
    assert precompute.clean(evidence("llm", "nan"))["quote"] == ""


def test_only_keyword_rows_are_removed_from_the_cache(tmp_path, monkeypatch):
    f = tmp_path / "cache.csv"
    pd.DataFrame({"citing_case": ["a", "b"], "source": ["keyword", "llm"]}).to_csv(f, index=False)
    monkeypatch.setattr(precompute.tool, "CACHE", f)
    assert precompute.drop_keyword_rows() == 1
    assert list(pd.read_csv(f)["citing_case"]) == ["b"]


def test_precompute_needs_the_full_opinions(tmp_path, monkeypatch):
    monkeypatch.setattr(precompute, "DATA", tmp_path)
    assert precompute.missing_opinions() == list(precompute.OPINIONS)
    for f in precompute.OPINIONS:
        (tmp_path / f).touch()
    assert precompute.missing_opinions() == []


def test_one_failed_label_does_not_affect_other_dissents():
    failed = row(1990, "", source="", conf=0, quote="")
    dissents = {"bad#1": [failed], "good#1": [row(1990, "cited")]}
    r = {"complete": precompute.covers_all(["bad#1", "good#1"], dissents), "dissents": dissents}
    assert influence("bad#1", None, r)["status"] == "not_ready"
    assert influence("good#1", None, r)["label"] == "cited"
    assert influence("no_references#1", None, r)["status"] == "none_found"
    assert not precompute.covers_all(["bad#1", "not_run#1"], dissents)
