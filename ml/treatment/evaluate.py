"""
Score treatment classifiers against the team's human labels.

Answer key (gold label) for each row, in this order:
  1. agreed   - data_pipeline/labeling/labels_agreed.csv (columns: id, label), the labels
                we settle on after discussing disagreements. Always wins when present.
  2. single   - only one person labeled the row: their label
  3. unanimous / majority - more than half of the people who labeled the row chose it
  4. otherwise the row is UNRESOLVED (e.g. 1-1 or 1-1-1). It is left out of the scores
     and listed so we can discuss it. Ties are never broken automatically.
Blank cells (rows a person wasn't assigned) are ignored.

Failed AI answers (blank or not one of the 6 labels) count as WRONG, not as "cited".
Each classifier also reports coverage (share of rows it answered) and accuracy on the
rows it answered, so a failure can't hide.

Scores are reported twice, as labeling_rules.md asks: on all rows, and without the
hand-picked known pairs (they are examples, not proof). Rows per gold label are printed.

    python -m ml.treatment.evaluate                  # every ml/outputs/treatment_*.csv
    python -m ml.treatment.evaluate --min-labelers 2 # only rows 2+ people labeled
Writes ml/outputs/treatment_eval.csv and ml/outputs/unresolved_rows.csv

Only run this after all three label files are finished (see the main README, section 2).
"""
from __future__ import annotations

import argparse
from collections import Counter
from pathlib import Path

import pandas as pd
from sklearn.metrics import accuracy_score, cohen_kappa_score, f1_score, precision_recall_fscore_support

from ml.config import LABELING, LABELS, OUT

PEOPLE = ["akshara", "ynez", "sanjavan"]
AGREED_FILE = "labels_agreed.csv"
FAILED = "(failed)"
ORDER = ["cited_to_reject", "cited", "favorable", "relied_on", "adopted"]   # not_about_this_dissent has no rank
POSITIVE = {"relied_on", "adopted"}
# The known pairs build_labeling_sample.py always includes (cited dissent, later majority), by name prefix.
HAND_PICKED = [("Grady v. Corbin", "United States v. Dixon"), ("Stanford v. Kentucky", "Roper v. Simmons"),
               ("Bowers v. Hardwick", "Lawrence v. Texas"), ("Metro Broadcasting", "Adarand"),
               ("Poe v. Ullman", "Planned Parenthood"), ("Stone v. Powell", "United States v. Leon")]


# ------------------------------------------------------------------ human labels
def human_labels(labeling_dir: Path = LABELING) -> pd.DataFrame:
    """One column per person (rows = sample ids). Blank = not labeled."""
    cols = {}
    for who in PEOPLE:
        f = Path(labeling_dir) / f"labels_{who}.xlsx"
        if f.exists():
            df = pd.read_excel(f, sheet_name="Label", dtype=str).fillna("")
            cols[who] = df.set_index("id")["label"].str.strip()
    return pd.DataFrame(cols)


def agreed_labels(labeling_dir: Path = LABELING) -> pd.Series:
    f = Path(labeling_dir) / AGREED_FILE
    if not f.exists():
        return pd.Series(dtype=str)
    df = pd.read_csv(f, dtype=str).fillna("")
    s = df.set_index("id")["label"].str.strip()
    bad = s[(s != "") & ~s.isin(LABELS)]
    if len(bad):
        raise ValueError(f"{AGREED_FILE}: labels not in the list for rows {list(bad.index)[:10]}")
    return s[s != ""]


def gold_table(h: pd.DataFrame, agreed: pd.Series | None = None, min_labelers: int = 1) -> pd.DataFrame:
    """Every row with at least one human label: gold label (or None), how it was decided, and the votes."""
    agreed = agreed if agreed is not None else pd.Series(dtype=str)
    rows = []
    for rid, row in h.iterrows():
        votes = [v for v in row if v in LABELS]
        if rid in agreed.index:
            rows.append({"id": rid, "label": agreed[rid], "how": "agreed", "n_labelers": len(votes), "votes": votes})
            continue
        if not votes or len(votes) < min_labelers:
            continue
        top, n = Counter(votes).most_common(1)[0]
        if len(votes) == 1:
            how = "single"
        elif n == len(votes):
            how = "unanimous"
        elif n > len(votes) / 2:
            how = "majority"
        else:
            top, how = None, "unresolved"
        rows.append({"id": rid, "label": top, "how": how, "n_labelers": len(votes), "votes": votes})
    return pd.DataFrame(rows, columns=["id", "label", "how", "n_labelers", "votes"]).set_index("id")


def gold(h: pd.DataFrame, min_labelers: int = 1, agreed: pd.Series | None = None) -> pd.Series:
    """Resolved gold labels only (unresolved rows left out). Used by ml/treatment/tool.py."""
    if agreed is None:
        agreed = agreed_labels()
    t = gold_table(h, agreed, min_labelers)
    return t.loc[t["label"].notna(), "label"]


# ------------------------------------------------------------------ scoring
def score(y_true: pd.Series, y_pred: pd.Series) -> dict:
    """y_pred may contain FAILED; it counts as wrong everywhere."""
    answered = y_pred != FAILED
    m = {"n": len(y_true), "n_failed": int((~answered).sum()),
         "coverage": float(answered.mean()) if len(y_true) else 0.0,
         "accuracy": accuracy_score(y_true, y_pred),
         "accuracy_answered": accuracy_score(y_true[answered], y_pred[answered]) if answered.any() else 0.0,
         "macro_f1": f1_score(y_true, y_pred, labels=LABELS, average="macro", zero_division=0)}
    p, r, f, s = precision_recall_fscore_support(y_true, y_pred, labels=LABELS, zero_division=0)
    for i, l in enumerate(LABELS):
        m[f"{l}_p"], m[f"{l}_r"], m[f"{l}_f1"], m[f"{l}_n"] = p[i], r[i], f[i], int(s[i])
    ranked = y_true.isin(ORDER) & y_pred.isin(ORDER)
    if ranked.sum() > 1 and y_true[ranked].nunique() > 1:
        m["weighted_kappa"] = cohen_kappa_score(y_true[ranked], y_pred[ranked], labels=ORDER, weights="linear")
    bt, bp = y_true.isin(POSITIVE), y_pred.isin(POSITIVE)
    tp = int((bt & bp).sum())
    m["vind_precision"] = tp / bp.sum() if bp.sum() else 0.0
    m["vind_recall"] = tp / bt.sum() if bt.sum() else 0.0
    m["vind_f1"] = (2 * m["vind_precision"] * m["vind_recall"] / (m["vind_precision"] + m["vind_recall"])
                    if tp else 0.0)
    return m


def predictions(path: Path) -> pd.Series:
    """Classifier labels by id; anything blank or not one of the 6 labels becomes FAILED."""
    pred = pd.read_csv(path, dtype={"label": str}).set_index("id")["label"].fillna("").str.strip()
    return pred.where(pred.isin(LABELS), FAILED)


def hand_picked_ids(labeling_dir: Path = LABELING) -> set:
    s = pd.read_csv(Path(labeling_dir) / "labeling_sample_v1.csv", dtype=str)
    hit = pd.Series(False, index=s.index)
    for cited, citing in HAND_PICKED:
        hit |= s["cited_name"].str.startswith(cited, na=False) & s["citing_name"].str.startswith(citing, na=False)
    return set(s.loc[hit, "id"])


def evaluate(pred_dir: Path = OUT, labeling_dir: Path = LABELING, min_labelers: int = 1) -> pd.DataFrame:
    h = human_labels(labeling_dir)
    agreed = agreed_labels(labeling_dir)
    t = gold_table(h, agreed, min_labelers)
    print(f"Label files: {list(h.columns)} | agreed labels: {len(agreed)}")
    if t.empty:
        raise SystemExit("No human labels yet. Fill in data_pipeline/labeling/labels_<name>.xlsx first.")

    print("How each gold label was decided:", t["how"].value_counts().to_dict())
    unresolved = t[t["how"] == "unresolved"]
    if len(unresolved):
        print(f"{len(unresolved)} rows have no majority and are LEFT OUT until they're in {AGREED_FILE}: "
              f"{list(unresolved.index)}")
    shared_not_agreed = t[(t["n_labelers"] >= 2) & (t["how"] != "agreed")]
    if len(shared_not_agreed):
        print(f"Not final: {len(shared_not_agreed)} rows labeled by 2+ people aren't in {AGREED_FILE} yet.")

    g = t.loc[t["label"].notna(), "label"]
    print(f"Rows scored: {len(g)} | rows per gold label:", g.value_counts().reindex(LABELS, fill_value=0).to_dict(), "\n")
    picked = hand_picked_ids(labeling_dir)

    rows = []
    for f in sorted(Path(pred_dir).glob("treatment_*.csv")):
        if f.name == "treatment_eval.csv":
            continue
        pred = predictions(f)
        for subset, ids in (("all", g.index), ("no_hand_picked", g.index.difference(list(picked)))):
            ids = ids.intersection(pred.index)
            if not len(ids):
                continue
            rows.append({"classifier": f.stem.removeprefix("treatment_"), "rows": subset,
                         **score(g[ids], pred[ids])})
    res = pd.DataFrame(rows)
    if res.empty:
        print(f"No classifier outputs in {pred_dir} (run ml.treatment.classify first).")
        return res
    show = [c for c in ["classifier", "rows", "n", "n_failed", "coverage", "accuracy", "accuracy_answered",
                        "macro_f1", "weighted_kappa", "vind_precision", "vind_recall", "vind_f1"] if c in res]
    print(res[show].round(3).to_string(index=False))
    Path(pred_dir).mkdir(parents=True, exist_ok=True)
    res.to_csv(Path(pred_dir) / "treatment_eval.csv", index=False)
    unresolved.assign(votes=unresolved["votes"].map(", ".join)).to_csv(Path(pred_dir) / "unresolved_rows.csv")
    print(f"\nFull per-label scores -> {Path(pred_dir) / 'treatment_eval.csv'}")
    return res


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--min-labelers", type=int, default=1)
    ap.add_argument("--pred-dir", default=str(OUT))
    ap.add_argument("--labeling-dir", default=str(LABELING))
    a = ap.parse_args()
    evaluate(Path(a.pred_dir), Path(a.labeling_dir), a.min_labelers)


if __name__ == "__main__":
    main()
