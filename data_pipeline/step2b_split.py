"""
Step 2b: some Harvard files put several opinions in one block of text
(e.g. the dissents sit inside the 'majority'). This cuts them apart at the
headings judges use, like:
    "Justice Scalia, with whom The Chief Justice ... join, dissenting."
No internet needed. Reads data/opinions.csv, writes data/opinions_split.csv.
"""
import re, sys
import pandas as pd
# optional: python step2b_split.py <input.csv> <output.csv>
IN = sys.argv[1] if len(sys.argv) > 2 else None
OUT = sys.argv[2] if len(sys.argv) > 2 else "data/opinions_split.csv"

HEADER = re.compile(
    r"(?:Chief )?Justice ([A-Z][A-Za-z’']+)"          # who
    r"(?:, with whom [^.]{0,400}?)?"                    # optional 'with whom ... join'
    r", (dissenting|concurring(?: in [^.]{0,80})?)\.",  # role
)


def kind_from(role):
    role = role.lower()
    if "dissent" in role and "concur" in role:
        return "concur_and_dissent"
    return "dissent" if "dissent" in role else "concurrence"


import os
ops = pd.read_csv(IN or ("data/opinions_all.csv" if os.path.exists("data/opinions_all.csv") else "data/opinions.csv"))
rows = []
n_split = 0
for _, r in ops.iterrows():
    text = str(r["text"]) if pd.notna(r["text"]) else ""
    # headings after the first 200 characters start a new opinion
    cuts = [m for m in HEADER.finditer(text) if m.start() > 200]
    if not cuts:
        rows.append(r.to_dict())
        continue
    n_split += 1
    bounds = [0] + [m.start() for m in cuts] + [len(text)]
    for i in range(len(bounds) - 1):
        piece = text[bounds[i]:bounds[i + 1]].strip()
        new = r.to_dict()
        new["text"] = piece
        new["n_chars"] = len(piece)
        if i > 0:
            m = cuts[i - 1]
            new["kind"] = kind_from(m.group(2))
            new["author"] = m.group(1).replace("’", "'")
            new["author_raw"] = m.group(0)[:120]
        new["split_from_block"] = i > 0
        rows.append(new)

out = pd.DataFrame(rows)
out["split_from_block"] = out.get("split_from_block", pd.Series(False, index=out.index)).astype("boolean").fillna(False)
out.to_csv(OUT, index=False)

if IN and "older" in IN:
    print(f"Blocks split: {n_split} | opinions {len(ops):,} -> {len(out):,}")
    print(out["kind"].value_counts().to_string()); sys.exit()
cases = pd.read_csv("data/cases_clean.csv")
has_diss = set(out.loc[out["kind"].str.contains("dissent"), "case_id"])
should = set(cases.loc[cases["n_dissents"] >= 1, "case_id"]) & set(out["case_id"])
gap = sorted(should - has_diss)

# dissents found vs dissent votes, per case
n_ops = out[out["kind"].str.contains("dissent")].groupby("case_id").size()
print(f"Blocks split: {n_split}")
print(f"Opinions: {len(ops):,} -> {len(out):,}")
print(out["kind"].value_counts().to_string())
print(f"\nCases with dissent votes but no dissent text: {len(gap)} of {len(should)}  (was 116)")
print(gap[:20])
print("\nUnanimous cases that now show a dissent (should be ~0):",
      len(set(n_ops.index) & set(cases.loc[cases['n_dissents'] == 0, 'case_id'])))
print("\nSpot check, Boumediene:")
print(out[out.case_name.str.contains("Boumediene", na=False)][["kind", "author", "n_chars"]].to_string())
