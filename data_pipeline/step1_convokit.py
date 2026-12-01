"""
Step 1: Load Supreme Court oral arguments + votes from ConvoKit
and save 3 clean tables as CSV.

Setup (run once in your terminal):
    pip install convokit pandas

Run:
    python step1_convokit.py

Outputs (in a folder called data/):
    cases.csv       one row per case: who won, how many judges dissented
    votes.csv       one row per (case, judge): which side they voted for, dissented or not
    utterances.csv  one row per thing said at oral argument: who said it, which side, text
"""

import os
import pandas as pd
from convokit import Corpus, download

# Start small. Add more years once this works, e.g. range(2010, 2020)
YEARS = range(2000, 2024)  # 2000-2023

# Side codes used by ConvoKit
SIDE_NAMES = {0: "respondent", 1: "petitioner", 2: "amicus", 3: "unknown"}

os.makedirs("data", exist_ok=True)

case_rows = []
vote_rows = []
utt_rows = []

for year in YEARS:
    print(f"Downloading {year}...")
    try:
        corpus = Corpus(filename=download(f"supreme-{year}"))
    except Exception as e:
        print(f"   {year} not available from ConvoKit, skipping ({type(e).__name__}: {str(e)[:120]})")
        continue

    for conv in corpus.iter_conversations():
        meta = conv.meta
        case_id = meta.get("case_id")
        win_side = meta.get("win_side")           # 1 = petitioner won, 0 = respondent won
        votes_side = meta.get("votes_side") or {}  # judge -> side they voted for
        advocates = meta.get("advocates") or {}    # lawyer -> {"side": ..., "role": ...}

        # ---- votes: a judge dissented if they voted for the side that lost ----
        n_dissents = 0
        for judge, vote in votes_side.items():
            if win_side in (0, 1) and vote in (0, 1):
                dissented = int(vote != win_side)
            else:
                dissented = None  # outcome or vote missing
            n_dissents += dissented or 0
            vote_rows.append({
                "year": year,
                "case_id": case_id,
                "conversation_id": conv.id,
                "judge": judge,
                "voted_for": SIDE_NAMES.get(vote, "unavailable"),
                "dissented": dissented,
            })

        # ---- utterances: everything said at the hearing ----
        n_utts = 0
        for utt in conv.iter_utterances():
            speaker_id = utt.speaker.id
            speaker_type = utt.speaker.meta.get("type")  # J = judge, A = advocate (lawyer)
            side = None
            if speaker_type == "A":
                side = SIDE_NAMES.get((advocates.get(speaker_id) or {}).get("side"), "unknown")
            utt_rows.append({
                "year": year,
                "case_id": case_id,
                "conversation_id": conv.id,
                "utterance_id": utt.id,
                "speaker": speaker_id,
                "speaker_type": {"J": "judge", "A": "lawyer"}.get(speaker_type, "unknown"),
                "lawyer_side": side,
                "text": utt.text,
            })
            n_utts += 1

        case_rows.append({
            "year": year,
            "case_id": case_id,
            "conversation_id": conv.id,
            "winner": SIDE_NAMES.get(win_side, "unclear"),
            "n_judges_voting": len(votes_side),
            "n_dissents": n_dissents,
            "n_utterances": n_utts,
        })

cases = pd.DataFrame(case_rows)
print("\nYears loaded:", sorted(cases["year"].unique()))
votes = pd.DataFrame(vote_rows)
utts = pd.DataFrame(utt_rows)

cases.to_csv("data/cases.csv", index=False)
votes.to_csv("data/votes.csv", index=False)
utts.to_csv("data/utterances.csv", index=False)

# ---- quick sanity check ----
print("\nDone! Saved to data/")
print(f"  cases:      {len(cases):,} rows")
print(f"  votes:      {len(votes):,} rows")
print(f"  utterances: {len(utts):,} rows")
print("\nHow many dissents per case:")
print(cases["n_dissents"].value_counts().sort_index())
print("\nDissent rate by judge:")
print(votes.groupby("judge")["dissented"].mean().sort_values(ascending=False).round(2))
