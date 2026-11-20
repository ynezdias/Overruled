"""
Train and evaluate judicial vote prediction (Tool B).

Task: for each (case, justice), predict a vote for the petitioner or the respondent,
using only information available on the argument date (see features.py).
Split by TERM, never at random:
    train 2000-2012 | validation 2013-2015 | test 2016-2019

Methods compared:
    always_petitioner   the classic baseline (the Court reverses most cases it takes)
    justice_history     the justice's own past petitioner rate > 0.5
    logreg              logistic regression on all features
    gboost              gradient-boosted trees on all features
Each model is tuned on train, checked on validation, then refit on train+validation
and scored on test once.

    python -m ml.votes.train
Writes ml/outputs/votes_metrics.csv, votes_test_predictions.csv
"""
from __future__ import annotations

import numpy as np
import pandas as pd
from sklearn.ensemble import HistGradientBoostingClassifier
from sklearn.linear_model import LogisticRegression
from sklearn.metrics import accuracy_score, f1_score, precision_score, recall_score
from sklearn.pipeline import make_pipeline
from sklearn.preprocessing import StandardScaler

from ml.config import OUT
from ml.votes.features import FEATURES, build, load_tables

TRAIN, VAL, TEST = range(2000, 2013), range(2013, 2016), range(2016, 2020)


def models():
    return {
        "logreg": make_pipeline(StandardScaler(), LogisticRegression(C=0.5, max_iter=2000)),
        "gboost": HistGradientBoostingClassifier(max_depth=3, learning_rate=0.05, max_iter=300,
                                                 l2_regularization=1.0, random_state=541),
    }


def metrics(y, p, prob=None) -> dict:
    m = {"accuracy": accuracy_score(y, p), "precision": precision_score(y, p, zero_division=0),
         "recall": recall_score(y, p, zero_division=0), "f1": f1_score(y, p, zero_division=0),
         "macro_f1": f1_score(y, p, average="macro", zero_division=0)}
    return m


def case_level(df: pd.DataFrame, pred_col: str) -> float:
    """Case outcome = majority of the justices' predicted votes; compare with the real majority."""
    g = df.groupby("case_id").agg(pred=(pred_col, "mean"), real=("y", "mean"))
    g = g[g["real"] != 0.5]
    return float(((g["pred"] > 0.5) == (g["real"] > 0.5)).mean())


def main():
    cases, votes, utts = load_tables()
    print(f"votes with a clear side: {len(votes):,} in {votes['case_id'].nunique():,} cases")
    df = build(votes, utts)

    # leak check: every history feature must come from cases decided before the argument
    leak = df["hist_max_decided"].notna() & (df["hist_max_decided"] >= df["argued"])
    assert not leak.any(), f"{int(leak.sum())} rows use a decision on/after their own argument date"

    split = df["year"].map(lambda y: "train" if y in TRAIN else "val" if y in VAL else "test" if y in TEST else None)
    tr, va, te = (df[split == s] for s in ("train", "val", "test"))
    print(f"train {len(tr):,} | val {len(va):,} | test {len(te):,} votes")

    rows, val_acc, preds = [], {}, te[["case_id", "judge", "year", "y"]].copy()

    def report(name, part, d, p):
        d = d.assign(_p=p)
        rows.append({"method": name, "split": part, "n": len(d), **metrics(d["y"], d["_p"]),
                     "case_accuracy": case_level(d, "_p")})

    for part, d in (("val", va), ("test", te)):
        report("always_petitioner", part, d, np.ones(len(d), int))
        report("justice_history", part, d, (d["j_pet_rate"] > 0.5).astype(int).values)
    preds["always_petitioner"] = 1
    preds["justice_history"] = (te["j_pet_rate"] > 0.5).astype(int).values

    for name, m in models().items():
        m.fit(tr[FEATURES], tr["y"])
        pv = m.predict(va[FEATURES])
        val_acc[name] = accuracy_score(va["y"], pv)
        report(name, "val", va, pv)
        # final: refit on train+val, then score test once
        m.fit(pd.concat([tr, va])[FEATURES], pd.concat([tr, va])["y"])
        pt = m.predict(te[FEATURES])
        report(name, "test", te, pt)
        preds[name] = pt
        preds[f"{name}_prob"] = m.predict_proba(te[FEATURES])[:, 1]

    res = pd.DataFrame(rows)
    OUT.mkdir(parents=True, exist_ok=True)
    res.to_csv(OUT / "votes_metrics.csv", index=False)
    preds.to_csv(OUT / "votes_test_predictions.csv", index=False)
    print("\n" + res.round(3).to_string(index=False))

    best = max(val_acc, key=val_acc.get)
    print(f"\nBest on validation: {best} ({val_acc[best]:.3f}). The agent tool (ml/votes/tool.py) refits it "
          f"on cases decided before each as_of, so no saved model can leak the future.")
    lr = models()["logreg"].fit(pd.concat([tr, va])[FEATURES], pd.concat([tr, va])["y"])
    coef = pd.Series(lr[-1].coef_[0], index=FEATURES).sort_values(key=abs, ascending=False)
    print("\nLogistic regression weights (standardized; + = leans petitioner):\n" + coef.round(3).to_string())


if __name__ == "__main__":
    main()
