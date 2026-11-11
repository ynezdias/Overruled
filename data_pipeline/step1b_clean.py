"""
Step 1b: clean the step 1 tables.
- Cases argued twice appear twice: keep one row per case.
- Cases with an unclear winner: dissent count set to blank (not 0).
Writes data/cases_clean.csv and data/votes_clean.csv. Utterances stay as they are
(both hearings of a re-argued case are real transcripts).
"""
import pandas as pd

cases = pd.read_csv("data/cases.csv")
votes = pd.read_csv("data/votes.csv")

# Unclear outcome -> we can't say who dissented
unclear = cases["winner"].isin(["unclear", "unavailable"])
cases.loc[unclear, "n_dissents"] = pd.NA

# One row per case (votes are the same across both hearings)
cases_clean = cases.drop_duplicates("case_id", keep="first")
votes_clean = votes.drop_duplicates(["case_id", "judge"], keep="first")

cases_clean.to_csv("data/cases_clean.csv", index=False)
votes_clean.to_csv("data/votes_clean.csv", index=False)

print(f"cases: {len(cases):,} -> {len(cases_clean):,}")
print(f"votes: {len(votes):,} -> {len(votes_clean):,}")
print(f"unclear outcome (dissents left blank): {int(unclear.sum())}")
print("\nDissents per case:")
print(cases_clean["n_dissents"].value_counts(dropna=False).sort_index())
print("\nShare unanimous:", round((cases_clean["n_dissents"] == 0).mean(), 3))
print("Share 5-4:      ", round((cases_clean["n_dissents"] == 4).mean(), 3))
