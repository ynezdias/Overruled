"""
How often do we agree? Compares the three labeling files.

Put the filled-in files in data_pipeline/labeling/ (labels_akshara.xlsx,
labels_ynez.xlsx, labels_sanjavan.xlsx), then from the main project folder:
    python data_pipeline/labeling/agreement.py

If labeling_split.csv is here, each person only labels their own rows from it
(e.g. 50 each: 25 shared by all three + 25 each alone), and agreement is measured
on the shared rows. Without it, everyone labels all rows.

It first checks every file. If a file is missing, blank, unreadable or not
finished, it says which rows are left and stops WITHOUT printing kappa, because
kappa from unfinished files means nothing.
    --partial   also print a PRELIMINARY check on rows everyone has labeled so far
                (for spotting confusion early; never report these numbers)
    --dir PATH  read the label files from another folder (for testing)

Reports (only when all three files are finished)
  (on the rows everyone was given)
  - raw agreement: share of rows where two people chose the same label
  - Cohen's kappa for each pair: agreement corrected for chance
        kappa = (p_o - p_e) / (1 - p_e)
        p_o = observed agreement, p_e = agreement expected by chance from each person's label mix
  - Fleiss' kappa for all three together
  - the rows we disagree on, to discuss at the sync -> disagreements.csv
Rough reading of kappa: < 0.4 weak, 0.4-0.6 moderate, 0.6-0.8 good, > 0.8 very good.
"""
import argparse
import math
import sys
from itertools import combinations
from pathlib import Path

import pandas as pd

HERE = Path(__file__).resolve().parent
PEOPLE = ["akshara", "ynez", "sanjavan"]
LABELS = ["not_about_this_dissent", "cited", "cited_to_reject", "favorable", "relied_on", "adopted"]
SAMPLE = HERE / "labeling_sample_v1.csv"
SPLIT = "labeling_split.csv"   # columns akshara, ynez, sanjavan: the row ids each person labels


def clean_label(x):
    """'Relied on ' -> 'relied_on'. Blank stays blank."""
    return str(x).strip().lower().replace("-", "_").replace(" ", "_")


def expected_ids(folder):
    """The 100 row ids everyone should label."""
    for f in (folder / SAMPLE.name, SAMPLE):
        try:
            ids = pd.read_csv(f, dtype=str, usecols=["id"])["id"].dropna().str.strip()
            ids = ids[ids != ""]
            if len(ids):
                return list(dict.fromkeys(ids))
        except Exception:
            pass
    return None


def load_split(folder):
    """{person: [ids]} from labeling_split.csv, or None if there's no split file."""
    f = folder / SPLIT
    if not f.exists():
        f = HERE / SPLIT
    if not f.exists():
        return None
    df = pd.read_csv(f, dtype=str)
    df.columns = [str(c).strip().split()[0].lower() for c in df.columns]
    missing = [w for w in PEOPLE if w not in df.columns]
    if missing:
        raise SystemExit(f"{f.name} needs a column for each person; missing {missing}")
    return {w: list(dict.fromkeys(df[w].dropna().str.strip().loc[lambda x: x != ""])) for w in PEOPLE}


def load(folder, who):
    """Returns (labels Series indexed by id, problem message or None)."""
    f = folder / f"labels_{who}.xlsx"
    if not f.exists():
        return None, "file not found"
    if f.stat().st_size == 0:
        return None, "file is empty (0 bytes)"
    try:
        df = pd.read_excel(f, sheet_name="Label", dtype=str)
    except ValueError as e:
        return None, f"no 'Label' sheet ({e})"
    except Exception as e:
        return None, f"can't open it ({type(e).__name__}: {e}). Is it still open in Excel?"
    df.columns = [str(c).strip().lower() for c in df.columns]
    if "id" not in df.columns or "label" not in df.columns:
        return None, f"the Label sheet needs 'id' and 'label' columns, found {list(df.columns)}"
    df = df.fillna("")
    df["id"] = df["id"].astype(str).str.strip()
    df = df[df["id"] != ""]
    if df["id"].duplicated().any():
        dups = sorted(df.loc[df["id"].duplicated(), "id"].unique())
        return None, f"duplicate ids: {dups[:10]}"
    return df.set_index("id")["label"].map(clean_label), None


def check(s, ids):
    """Status of one person's file: (finished?, message)."""
    if ids is None:
        ids = list(s.index)
    s = s.reindex(ids).fillna("")
    filled = s[s != ""]
    bad = filled[~filled.isin(LABELS)]
    blank = [i for i in ids if s[i] == ""]
    parts = [f"{len(filled) - len(bad)} of {len(ids)} rows labeled"]
    if blank:
        parts.append(f"blank: {short(blank)}")
    if len(bad):
        parts.append("not a valid label: " + ", ".join(f"{i}='{v}'" for i, v in list(bad.items())[:5])
                     + (" ..." if len(bad) > 5 else ""))
    return (not blank and not len(bad)), "; ".join(parts)


def short(ids, n=8):
    return ", ".join(ids[:n]) + (f" ... (+{len(ids) - n} more)" if len(ids) > n else "")


def cohen_kappa(a, b):
    """(kappa, raw agreement). kappa is nan when chance agreement is 100% (everyone used one label)."""
    if len(a) == 0:
        return math.nan, math.nan
    p_o = (a == b).mean()
    p_e = sum((a == k).mean() * (b == k).mean() for k in LABELS)
    return ((p_o - p_e) / (1 - p_e) if p_e < 1 else math.nan), p_o


def fleiss_kappa(done):
    """done: rows = items, columns = people, every cell a valid label."""
    if len(done) == 0 or done.shape[1] < 2:
        return math.nan
    table = pd.DataFrame({k: (done == k).sum(axis=1) for k in LABELS})
    n = done.shape[1]                                  # raters per item
    p_j = table.sum(axis=0) / table.values.sum()       # share of all votes per label
    P_i = ((table ** 2).sum(axis=1) - n) / (n * (n - 1))
    P_bar, P_e = P_i.mean(), (p_j ** 2).sum()
    return (P_bar - P_e) / (1 - P_e) if P_e < 1 else math.nan


def fmt(k):
    return "n/a (only one label used)" if math.isnan(k) else f"{k:.2f}"


def report(done, folder, write_csv):
    print("Pairwise agreement")
    for a, b in combinations(done.columns, 2):
        k, p = cohen_kappa(done[a], done[b])
        print(f"  {a:>9} vs {b:<9}  raw {p:.0%}   Cohen's kappa {fmt(k)}")

    if done.shape[1] >= 3:
        print(f"\nAll {done.shape[1]} together: Fleiss' kappa {fmt(fleiss_kappa(done))}")

    print("\nHow each label was used (count per person)")
    counts = pd.DataFrame({w: done[w].value_counts() for w in done.columns}).reindex(LABELS).fillna(0).astype(int)
    print(counts.to_string())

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

    if not write_csv:
        return
    dis = done[done.nunique(axis=1) > 1]
    try:
        info = pd.read_csv(folder / SAMPLE.name if (folder / SAMPLE.name).exists() else SAMPLE, dtype=str)
        info = info.set_index("id")[["dissent_author", "cited_name", "cited_year", "citing_name", "citing_year", "passage"]]
        dis = dis.join(info)
    except Exception as e:
        print(f"(Couldn't add case names and passages to the csv: {e})")
    out = folder / "disagreements.csv"
    dis.to_csv(out)
    print(f"\n{len(dis)} rows to discuss -> {out}")


def main():
    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument("--partial", action="store_true", help="also show a preliminary check on rows labeled so far")
    ap.add_argument("--dir", type=Path, default=HERE, help="folder with labels_<name>.xlsx")
    args = ap.parse_args()
    folder = args.dir.resolve()

    ids = expected_ids(folder)
    if ids is None:
        print("Note: couldn't read labeling_sample_v1.csv, so I can't tell which rows should be there.\n")

    split = load_split(folder)
    if split:
        shared = [i for i in split[PEOPLE[0]] if all(i in split[w] for w in PEOPLE)]
        print(f"Using {SPLIT}: " + ", ".join(f"{w} {len(split[w])} rows" for w in PEOPLE)
              + f", {len(shared)} shared by all three\n")

    print("Label files")
    labels, all_finished = {}, True
    for who in PEOPLE:
        mine = split[who] if split else ids
        s, problem = load(folder, who)
        if problem:
            print(f"  {who:>9}: NOT READY - {problem}")
            all_finished = False
            continue
        finished, msg = check(s, mine)
        if split:
            extra = [i for i in s.index if s[i] != "" and i not in set(mine)]
            if extra:
                msg += f"; labeled rows that aren't yours (ignored): {short(extra)}"
        print(f"  {who:>9}: {'finished' if finished else 'NOT FINISHED'} - {msg}")
        all_finished &= finished
        labels[who] = s.reindex(mine if mine is not None else s.index).fillna("")
    print()

    if all_finished:
        done = pd.DataFrame(labels)
        if split:
            done = done.loc[shared]
        print(f"Rows labeled by everyone: {len(done)}\n")
        if len(done) < 40:
            print(f"(Only {len(done)} shared rows, so kappa is rough: one row changes it a lot.)\n")
        report(done, folder, write_csv=True)
        return 0

    print("Not all three files are finished, so no kappa yet (it would mean nothing).")
    if not args.partial:
        print("Fill in the rows listed above. To peek at the rows done so far, add --partial.")
        return 1

    started = {w: s for w, s in labels.items() if s.isin(LABELS).any()}
    if len(started) < 2:
        print("--partial needs at least two people with some labels.")
        return 1
    df = pd.DataFrame(started)
    if split:
        df = df.loc[[i for i in shared if i in df.index]]
    done = df[df.isin(LABELS).all(axis=1)]
    print(f"\nPRELIMINARY - don't report. {len(done)} rows labeled by {', '.join(started)}:\n")
    if len(done) == 0:
        print("No row is labeled by all of them yet.")
        return 1
    report(done, folder, write_csv=False)
    return 1


if __name__ == "__main__":
    sys.exit(main())
