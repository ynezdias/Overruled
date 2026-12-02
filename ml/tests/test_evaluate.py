"""
Tests for ml/treatment/evaluate.py, on made-up label files in a temporary folder
(never the real labels or AI outputs).

    python -m pytest ml/tests/test_evaluate.py -q
"""
import pandas as pd
import pytest

from ml.treatment.evaluate import FAILED, evaluate, gold, gold_table, human_labels, predictions, score

IDS = ["S001", "S002", "S003", "S004", "S005", "S006"]


def write_labels(folder, who, labels):
    df = pd.DataFrame({"id": IDS, "passage": "x", "label": labels, "confidence (1-3)": "", "notes": ""})
    df.to_excel(folder / f"labels_{who}.xlsx", sheet_name="Label", index=False)


@pytest.fixture
def lab(tmp_path):
    #             S001      S002       S003         S004         S005      S006
    write_labels(tmp_path, "akshara",  ["cited", "adopted", "favorable", "cited",     "",      ""])
    write_labels(tmp_path, "ynez",     ["cited", "adopted", "relied_on", "favorable", "cited", ""])
    write_labels(tmp_path, "sanjavan", ["cited", "relied_on", "cited",   "",          "",      ""])
    pd.DataFrame({"id": IDS, "cited_name": ["Bowers v. Hardwick"] + ["Other v. Case"] * 5,
                  "citing_name": ["Lawrence v. Texas"] + ["Later v. Case"] * 5}).to_csv(
        tmp_path / "labeling_sample_v1.csv", index=False)
    return tmp_path


def test_gold_rules(lab):
    t = gold_table(human_labels(lab))
    assert t.loc["S001", ["label", "how"]].tolist() == ["cited", "unanimous"]
    assert t.loc["S002", ["label", "how"]].tolist() == ["adopted", "majority"]
    assert t.loc["S003", "how"] == "unresolved" and pd.isna(t.loc["S003", "label"])  # 1-1-1: no auto tie-break
    assert t.loc["S004", "how"] == "unresolved"                                       # 1-1 is a tie too
    assert t.loc["S005", ["label", "how"]].tolist() == ["cited", "single"]
    assert "S006" not in t.index                                                      # nobody labeled it


def test_agreed_file_wins(lab):
    pd.DataFrame({"id": ["S002", "S003"], "label": ["relied_on", "favorable"]}).to_csv(
        lab / "labels_agreed.csv", index=False)
    g = gold(human_labels(lab), agreed=pd.read_csv(lab / "labels_agreed.csv").set_index("id")["label"])
    assert g["S002"] == "relied_on" and g["S003"] == "favorable" and "S004" not in g.index


def test_failed_answers_count_as_wrong(lab):
    pd.DataFrame({"id": IDS, "label": ["", "adopted", "x", "cited", "nonsense", "cited"]}).to_csv(
        lab / "treatment_llm.csv", index=False)
    p = predictions(lab / "treatment_llm.csv")
    assert p["S001"] == FAILED and p["S005"] == FAILED and p["S002"] == "adopted"
    m = score(pd.Series(["cited", "adopted", "cited"]), pd.Series([FAILED, "adopted", "cited"]))
    assert m["n_failed"] == 1 and m["accuracy"] == pytest.approx(2 / 3) and m["accuracy_answered"] == 1.0
    assert m["cited_r"] == 0.5          # the failed row is a missed "cited", not a hit


def test_report_without_hand_picked(lab, tmp_path_factory):
    out = tmp_path_factory.mktemp("out")
    pd.DataFrame({"id": IDS, "label": ["cited", "adopted", "cited", "cited", "", "cited"]}).to_csv(
        out / "treatment_kw.csv", index=False)
    res = evaluate(out, lab).set_index("rows")
    assert res.loc["all", "n"] == 3                 # S001, S002, S005 (S003, S004 unresolved)
    assert res.loc["no_hand_picked", "n"] == 2      # S001 is Lawrence <- Bowers
    assert res.loc["all", "n_failed"] == 1          # S005
    assert (out / "unresolved_rows.csv").exists()
