"""
Tool B for the agent: predict each justice's vote in a case, as of a date.

    from ml.votes.tool import predict_votes
    predict_votes("2015_14-981", as_of="2015-12-09").to_dict()

`as_of` defaults to the case's argument date. The model is refit on every vote in
cases DECIDED before as_of, so nothing from the future (including this case's own
outcome) can reach it. Gradient-boosted trees (best on validation, see train.py);
refitting takes a few seconds.
"""
from __future__ import annotations

from functools import lru_cache

import numpy as np
import pandas as pd
from sklearn.ensemble import HistGradientBoostingClassifier

from ml.schemas import JusticeProfile, JusticeVote, VotePrediction
from ml.votes.features import FEATURES, build, load_tables



@lru_cache(maxsize=1)
def _tables():
    return load_tables()


@lru_cache(maxsize=1)
def _all_features():
    cases, votes, utts = _tables()
    return build(votes, utts)


def predict_votes(case_id: str, as_of: str | None = None) -> VotePrediction:
    cases, votes, utts = _tables()
    feats = _all_features()
    row = cases[cases["case_id"] == case_id]
    if row.empty:
        raise KeyError(f"unknown case_id {case_id!r}")
    argued = row["argued"].iloc[0]
    as_of_ts = pd.Timestamp(as_of) if as_of else argued
    caveats = []
    if as_of_ts > argued:
        caveats.append("as_of is after the argument; only cases decided before as_of are used for training, "
                       "but this case's own features are from its argument")
    if as_of_ts < argued:
        raise ValueError("as_of is before the argument: the hearing features don't exist yet")

    # training rows: votes in cases decided strictly before as_of
    train = feats[feats["decided"] < as_of_ts]
    if train["y"].nunique() < 2 or len(train) < 200:
        raise ValueError(f"only {len(train)} earlier votes before {as_of_ts.date()}: too few to train")
    model = HistGradientBoostingClassifier(max_depth=3, learning_rate=0.05, max_iter=300, l2_regularization=1.0,
                                           random_state=541).fit(train[FEATURES], train["y"])

    # this case's features: history recomputed as of as_of; hearing features from its own argument
    target = votes[votes["case_id"] == case_id].drop(columns="y", errors="ignore").assign(argued=as_of_ts)
    x = build(votes, utts, targets=target)
    prob = model.predict_proba(x[FEATURES])[:, 1]

    out_votes, profiles = [], []
    for i, r in enumerate(x.itertuples()):
        signals = [f"asked the petitioner {int(r.n_utt_pet)} questions, the respondent {int(r.n_utt_res)}"
                   if r.spoke else "did not speak at the argument",
                   f"voted for the petitioner in {r.j_pet_rate:.0%} of earlier cases (smoothed)"]
        out_votes.append(JusticeVote(justice=r.judge, p_petitioner=round(float(prob[i]), 3),
                                     predicted="petitioner" if prob[i] >= 0.5 else "respondent",
                                     top_signals=signals))
        past = votes[(votes["judge"] == r.judge) & (votes["decided"] < as_of_ts)]
        profiles.append(JusticeProfile(justice=r.judge, n_votes=len(past),
                                       petitioner_rate=round(float(past["y"].mean()), 3) if len(past) else 0.0,
                                       dissent_rate=round(float(past["dissented"].mean()), 3) if len(past) else 0.0))
    p_win = float(np.mean(prob >= 0.5))
    return VotePrediction(
        case_id=case_id, as_of=str(as_of_ts.date()), model="gboost-v1",
        predicted_winner="petitioner" if p_win > 0.5 else "respondent", p_petitioner_wins=round(p_win, 3),
        votes=out_votes, profiles=profiles,
        dates_used=[f"training votes decided through {train['decided'].max().date()}",
                    f"hearing transcript of {argued.date()}"],
        caveats=caveats + ["Martin-Quinn scores not included yet"])


if __name__ == "__main__":
    import json
    import sys
    cases, _, _ = _tables()
    cid = sys.argv[1] if len(sys.argv) > 1 else cases[cases["year"] == 2017]["case_id"].iloc[0]
    print(json.dumps(predict_votes(cid).to_dict(), indent=2, default=str))
