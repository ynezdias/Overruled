"""A tiny made-up dataset, so these tests never need the real data or a model."""
import json
import os
import sys
import tempfile
from pathlib import Path

ROOT = Path(__file__).resolve().parents[2]
TMP = Path(tempfile.mkdtemp(prefix="overruled_test_"))
os.environ["OVERRULED_DATA"] = str(TMP)            # must be set before ml.config is imported
os.environ["OLLAMA_URL"] = "http://127.0.0.1:9"    # nothing runs here, so no test can reach a model
sys.path[:0] = [str(ROOT), str(ROOT / "data_pipeline" / "agent")]


def doc(key, case, year, cited_year=None):
    return {"k": key, "c": case, "y": year, "a": "Doe", "v": int(cited_year is not None),
            "g": cited_year - year if cited_year else None, "f": cited_year, "n": int(cited_year is not None),
            "t": {"jeopardy": 1.0}, "x": "An excerpt."}


def ref(name, year, label, quote):
    return {"citing_case": name, "citing_name": name, "citing_year": year, "label": label,
            "confidence": 1.0, "source": "llm", "quote": quote}


DOCS = [doc("a#1", "Rejected v. State", 1970, 1980), doc("b#1", "Prose v. State", 1975), doc("c#1", "Quiet v. State", 1990)]
(TMP / "search_index.json").write_text(json.dumps({"idf": {"jeopardy": 2.0}, "docs": DOCS}))
(TMP / "explorer_data.json").write_text(json.dumps({"vind": []}))
(TMP / "treatments.json").write_text(json.dumps({"complete": True, "dissents": {
    "a#1": [ref("Later v. One", 1980, "cited_to_reject", "we reject that dissent")],
    "b#1": [ref("Later v. Two", 2003, "adopted", "the dissent was right")]}}))
