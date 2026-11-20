"""
Features for predicting each justice's vote, using ONLY what was known on the
day the case was argued (`as_of`).

Two kinds of features:
  history   - the justice's (and the Court's) votes in cases DECIDED before as_of
  hearing   - the oral argument itself (public on the argument day): how many
              questions / words each justice directed at each side. Justices tend
              to question the side they end up voting against more.

Effective dates (exact dates cover ~90% of cases; the rest fall back to the term):
  argued   = date_argued, else Oct 1 of the term year
  decided  = date_decided, else July 1 of the following year (every term ends by then)
"""
from __future__ import annotations

import math

import numpy as np
import pandas as pd

from ml.config import DATA

SIDES = ("petitioner", "respondent")


def load_tables() -> tuple[pd.DataFrame, pd.DataFrame, pd.DataFrame]:
    cases = pd.read_csv(DATA / "cases_clean.csv")
    votes = pd.read_csv(DATA / "votes_clean.csv")
    utts = pd.read_csv(DATA / "utterances.csv",
                       usecols=["case_id", "conversation_id", "utterance_id", "speaker", "speaker_type",
                                "lawyer_side", "text"])
    for t in (cases, votes):
        term_start = pd.to_datetime(t["year"].astype(int).astype(str) + "-10-01")
        term_end = pd.to_datetime((t["year"].astype(int) + 1).astype(str) + "-07-01")
        argued = pd.to_datetime(t["date_argued"], errors="coerce") if "date_argued" in t else pd.NaT
        decided = pd.to_datetime(t["date_decided"], errors="coerce") if "date_decided" in t else pd.NaT
        t["argued"] = pd.Series(argued, index=t.index).fillna(term_start)
        t["decided"] = pd.Series(decided, index=t.index).fillna(term_end)
    votes = votes[votes["voted_for"].isin(SIDES)].copy()
    votes["y"] = (votes["voted_for"] == "petitioner").astype(int)
    return cases, votes, utts


# ------------------------------------------------------------------ hearing features
def hearing_features(utts: pd.DataFrame) -> pd.DataFrame:
    """One row per (case_id, judge): questions and words aimed at each side.

    A justice's utterance is aimed at whichever side's lawyer spoke last
    (amicus and unknown-side segments are ignored)."""
    rows = []
    for (cid, _conv), g in utts.groupby(["case_id", "conversation_id"], sort=False):
        side = None
        cnt: dict[tuple[str, str], list[float]] = {}
        for sp, typ, ls, txt in g[["speaker", "speaker_type", "lawyer_side", "text"]].itertuples(index=False):
            if typ == "lawyer":
                side = ls if ls in SIDES else None
            elif typ == "judge" and side:
                c = cnt.setdefault((sp, side), [0, 0])
                c[0] += 1
                c[1] += len(str(txt).split())
        for (sp, s), (n, w) in cnt.items():
            rows.append({"case_id": cid, "judge": sp, "side": s, "n_utt": n, "n_words": w})
    if not rows:
        return pd.DataFrame(columns=["case_id", "judge"])
    df = pd.DataFrame(rows).groupby(["case_id", "judge", "side"])[["n_utt", "n_words"]].sum().unstack("side", fill_value=0)
    df.columns = [f"{a}_{b[:3]}" for a, b in df.columns]           # n_utt_pet, n_utt_res, n_words_pet, ...
    for c in ["n_utt_pet", "n_utt_res", "n_words_pet", "n_words_res"]:
        if c not in df:
            df[c] = 0
    df = df.reset_index()
    # positive = the justice pressed the RESPONDENT harder -> leans petitioner
    df["utt_lean"] = np.log1p(df["n_utt_res"]) - np.log1p(df["n_utt_pet"])
    df["word_lean"] = np.log1p(df["n_words_res"]) - np.log1p(df["n_words_pet"])
    # the whole bench, per case
    bench = df.groupby("case_id")[["n_utt_pet", "n_utt_res", "n_words_pet", "n_words_res"]].sum()
    bench["bench_utt_lean"] = np.log1p(bench["n_utt_res"]) - np.log1p(bench["n_utt_pet"])
    bench["bench_word_lean"] = np.log1p(bench["n_words_res"]) - np.log1p(bench["n_words_pet"])
    df = df.merge(bench[["bench_utt_lean", "bench_word_lean"]], on="case_id", how="left")
    df["utt_lean_rel"] = df["utt_lean"] - df["bench_utt_lean"]
    return df


# ------------------------------------------------------------------ history features
PRIOR = 5   # pseudo-votes for smoothing rates toward the Court's average


def history_features(votes: pd.DataFrame, targets: pd.DataFrame) -> pd.DataFrame:
    """For each target row (case_id, judge, argued), stats over votes with decided < argued.

    Also returns `hist_max_decided`: the latest decision date used, for the leak test."""
    v = votes.sort_values("decided")
    dec = v["decided"].values
    out = []
    for cid, as_of in targets[["case_id", "argued"]].drop_duplicates().itertuples(index=False):
        k = np.searchsorted(dec, np.datetime64(as_of), side="left")    # strictly before as_of
        past = v.iloc[:k]
        court = past["y"].mean() if len(past) else 0.6
        recent = past[past["decided"] >= as_of - pd.Timedelta(days=730)]
        court_recent = recent["y"].mean() if len(recent) else court
        by_j = past.groupby("judge")["y"].agg(["sum", "count"])
        by_j_recent = recent.groupby("judge")["y"].agg(["sum", "count"])
        by_j_diss = past.groupby("judge")["dissented"].mean()
        max_dec = past["decided"].max() if len(past) else pd.NaT
        for j in targets.loc[targets["case_id"] == cid, "judge"]:
            s, n = (by_j.loc[j, "sum"], by_j.loc[j, "count"]) if j in by_j.index else (0, 0)
            sr, nr = (by_j_recent.loc[j, "sum"], by_j_recent.loc[j, "count"]) if j in by_j_recent.index else (0, 0)
            out.append({"case_id": cid, "judge": j, "court_pet_rate": court, "court_pet_rate_2y": court_recent,
                        "j_pet_rate": (s + PRIOR * court) / (n + PRIOR),
                        "j_pet_rate_2y": (sr + PRIOR * court_recent) / (nr + PRIOR),
                        "j_n_votes": math.log1p(n),
                        "j_dissent_rate": float(by_j_diss.get(j, 0.15)) if not pd.isna(by_j_diss.get(j, np.nan)) else 0.15,
                        "hist_max_decided": max_dec})
    return pd.DataFrame(out)


FEATURES = ["court_pet_rate", "court_pet_rate_2y", "j_pet_rate", "j_pet_rate_2y", "j_n_votes", "j_dissent_rate",
            "utt_lean", "word_lean", "bench_utt_lean", "bench_word_lean", "utt_lean_rel",
            "n_utt_pet", "n_utt_res", "spoke"]


def build(votes: pd.DataFrame, utts: pd.DataFrame, targets: pd.DataFrame | None = None) -> pd.DataFrame:
    """Feature table, one row per (case, justice). `targets` defaults to every vote."""
    t = (votes if targets is None else targets)[["case_id", "judge", "year", "argued", "decided"] +
                                                (["y"] if "y" in (votes if targets is None else targets) else [])]
    hist = history_features(votes, t)
    hear = hearing_features(utts[utts["case_id"].isin(t["case_id"].unique())])
    df = t.merge(hist, on=["case_id", "judge"], how="left").merge(hear, on=["case_id", "judge"], how="left")
    df["spoke"] = df["n_utt_pet"].notna().astype(int)
    # bench lean is per case; copy it to silent justices before filling blanks
    for c in ["bench_utt_lean", "bench_word_lean"]:
        df[c] = df.groupby("case_id")[c].transform("first")
    for c in FEATURES:
        df[c] = df[c].fillna(0.0)
    return df
