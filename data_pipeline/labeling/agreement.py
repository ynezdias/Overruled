"""
How often do we agree? Compares the three labeling files.

Put the filled-in files in labeling/ (labels_akshara.xlsx, labels_ynez.xlsx, labels_sanjavan.xlsx), then:
    .venv/bin/pip install openpyxl
    .venv/bin/python labeling/agreement.py

Reports
  - raw agreement: share of rows where two people chose the same label
  - Cohen's kappa for each pair: agreement corrected for chance
        kappa = (p_o - p_e) / (1 - p_e)
        p_o = observed agreement, p_e = agreement expected by chance from each person's label mix
  - Fleiss' kappa for all three together
  - the rows we disagree on, to discuss at the sync -> labeling/disagreements.csv
Rough reading of kappa: < 0.4 weak, 0.4-0.6 moderate, 0.6-0.8 good, > 0.8 very good.
"""
from itertools import combinations
from pathlib import Path

import pandas as pd

HERE = Path(__file__).resolve().parent
PEOPLE = ["akshara", "ynez", "sanjavan"]
LABELS = ["not_about_this_dissent", "cited", "cited_to_reject", "favorable", "relied_on", "adopted"]


def load(who):
    f = HERE / f"labels_{who}.xlsx"
    if not f.exists():
        return None
    df = pd.read_excel(f, sheet_name="Label", dtype=str).fillna("")
    return df.set_index("id")["label"].str.strip()


def cohen_kappa(a, b):
    n = len(a)
    p_o = (a == b).mean()
    p_e = sum((a == k).mean() * (b == k).mean() for k in LABELS)
    return (p_o - p_e) / (1 - p_e) if p_e < 1 else 1.0, p_o


def fleiss_kappa(table):
    """table: rows = items, columns = labels, cells = how many people chose that label"""
    n = table.sum(axis=1).iloc[0]                      # raters per item
    p_j = table.sum(axis=0) / table.values.sum()       # share of all votes per label
    P_i = ((table ** 2).sum(axis=1) - n) / (n * (n - 1))
    P_bar, P_e = P_i.mean(), (p_j ** 2).sum()
    return (P_bar - P_e) / (1 - P_e) if P_e < 1 else 1.0


labels = {w: s for w in PEOPLE if (s := load(w)) is not None}
if len(labels) < 2:
    raise SystemExit("Need at least two filled-in files in labeling/ (labels_<name>.xlsx).")

df = pd.DataFrame(labels)
done = df[(df != "").all(axis=1)]
bad = done[~done.isin(LABELS).all(axis=1)]
if len(bad):
    print(f"Warning: {len(bad)} rows have a label that isn't in the list; they're skipped:", list(bad.index)[:10])
done = done[done.isin(LABELS).all(axis=1)]
print(f"Rows labeled by everyone: {len(done)} of {len(df)}\n")

print("Pairwise agreement")
for a, b in combinations(done.columns, 2):
    k, p = cohen_kappa(done[a], done[b])
    print(f"  {a:>9} vs {b:<9}  raw {p:.0%}   Cohen's kappa {k:.2f}")

if done.shape[1] >= 3:
    table = pd.DataFrame({k: (done == k).sum(axis=1) for k in LABELS})
    print(f"\nAll {done.shape[1]} together: Fleiss' kappa {fleiss_kappa(table):.2f}")

print("\nHow each label was used (count per person)")
print(pd.DataFrame({w: done[w].value_counts() for w in done.columns}).reindex(LABELS).fillna(0).astype(int).to_string())

# where do we disagree most? pairs of labels that get confused
pairs = {}
for a, b in combinations(done.columns, 2):
    for x, y in zip(done[a], done[b]):
        if x != y:
            key = tuple(sorted((x, y)))
            pairs[key] = pairs.get(key, 0) + 1
if pairs:
    print("\nMost common disagreements")
    for (x, y), c in sorted(pairs.items(), key=lambda t: -t[1])[:6]:
        print(f"  {x} vs {y}: {c}")

sample = pd.read_excel(HERE / f"labels_{next(iter(labels))}.xlsx", sheet_name="Label", dtype=str).set_index("id")
dis = done[done.nunique(axis=1) > 1].join(sample[["dissent (case, year)", "later majority (case, year)", "passage"]])
dis.to_csv(HERE / "disagreements.csv")
print(f"\n{len(dis)} rows to discuss -> labeling/disagreements.csv")
