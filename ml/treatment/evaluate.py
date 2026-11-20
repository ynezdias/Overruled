"""
Score treatment classifiers against the team's human labels.

Gold label per row = the label most labelers chose. Ties go to the LOWER label
(the labeling rules' tie-break). Rows nobody has labeled yet are skipped.

    python -m ml.treatment.evaluate                       # every ml/outputs/treatment_*.csv
    python -m ml.treatment.evaluate --min-labelers 2      # only rows with 2+ human labels

Reports, per classifier:
  accuracy, macro F1, per-label precision / recall / F1
  linear-weighted kappa on the ordered labels (cited_to_reject < cited < favorable < relied_on < adopted)
  "vindication" detection: relied_on or adopted vs everything else (precision / recall / F1)
  share of LLM answers whose quote was actually found in the passage
Writes ml/outputs/treatment_eval.csv
"""
from __future__ import annotations

import argparse
from collections import Counter

import pandas as pd
from sklearn.metrics import accuracy_score, cohen_kappa_score, f1_score, precision_recall_fscore_support

from ml.config import LABELING, LABELS, OUT

PEOPLE = ["akshara", "ynez", "sanjavan"]
ORDER = ["cited_to_reject", "cited", "favorable", "relied_on", "adopted"]   # not_about_this_dissent has no rank
POSITIVE = {"relied_on", "adopted"}


def human_labels() -> pd.DataFrame:
    cols = {}
    for who in PEOPLE:
        f = LABELING / f"labels_{who}.xlsx"
        if f.exists():
            df = pd.read_excel(f, sheet_name="Label", dtype=str).fillna("")
            cols[who] = df.set_index("id")["label"].str.strip()
    return pd.DataFrame(cols)


def gold(h: pd.DataFrame, min_labelers: int = 1) -> pd.Series:
    rank = {l: i for i, l in enumerate(LABELS)}

    def pick(row):
        votes = [v for v in row if v in LABELS]
        if len(votes) < min_labelers:
            return None
        c = Counter(votes)
        top = max(c.values())
        return min((l for l, n in c.items() if n == top), key=rank.get)   # tie -> lower label

    return h.apply(pick, axis=1).dropna()


def score(y_true: pd.Series, y_pred: pd.Series) -> dict:
    m = {"n": len(y_true), "accuracy": accuracy_score(y_true, y_pred),
         "macro_f1": f1_score(y_true, y_pred, labels=LABELS, average="macro", zero_division=0)}
    p, r, f, s = precision_recall_fscore_support(y_true, y_pred, labels=LABELS, zero_division=0)
    for i, l in enumerate(LABELS):
        m[f"{l}_p"], m[f"{l}_r"], m[f"{l}_f1"], m[f"{l}_n"] = p[i], r[i], f[i], int(s[i])
    ranked = y_true.isin(ORDER) & y_pred.isin(ORDER)
    if ranked.sum() > 1:
        m["weighted_kappa"] = cohen_kappa_score(y_true[ranked], y_pred[ranked], labels=ORDER, weights="linear")
    bt, bp = y_true.isin(POSITIVE), y_pred.isin(POSITIVE)
    tp = int((bt & bp).sum())
    m["vind_precision"] = tp / bp.sum() if bp.sum() else 0.0
    m["vind_recall"] = tp / bt.sum() if bt.sum() else 0.0
    m["vind_f1"] = (2 * m["vind_precision"] * m["vind_recall"] / (m["vind_precision"] + m["vind_recall"])
                    if tp else 0.0)
    return m


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--min-labelers", type=int, default=1)
    a = ap.parse_args()

    h = human_labels()
    g = gold(h, a.min_labelers)
    print(f"Human label files: {list(h.columns)} | rows with a gold label: {len(g)}")
    if g.empty:
        raise SystemExit("No human labels yet. Fill in data_pipeline/labeling/labels_<name>.xlsx first.")
    print("Gold label counts:", g.value_counts().to_dict(), "\n")

    rows = []
    for f in sorted(OUT.glob("treatment_*.csv")):
        if f.name == "treatment_eval.csv":
            continue
        pred = pd.read_csv(f, dtype={"label": str}).set_index("id")
        common = g.index.intersection(pred.index)
        yp = pred.loc[common, "label"].fillna("cited")      # a failed LLM call counts as the default label
        m = {"classifier": f.stem.removeprefix("treatment_"), **score(g[common], yp)}
        if "quote_found" in pred:
            m["quote_found"] = pred.loc[common, "quote_found"].astype(bool).mean()
        rows.append(m)
    res = pd.DataFrame(rows)
    show = [c for c in ["classifier", "n", "accuracy", "macro_f1", "weighted_kappa",
                        "vind_precision", "vind_recall", "vind_f1", "quote_found"] if c in res]
    print(res[show].round(3).to_string(index=False))
    res.to_csv(OUT / "treatment_eval.csv", index=False)
    print(f"\nFull per-label scores -> {OUT / 'treatment_eval.csv'}")


if __name__ == "__main__":
    main()
