"""
Step 4: exact hearing and decision dates for each case.

Harvard's case files begin with a header like
    "No. 13-1019. Argued Jan. 13, 2015. Decided April 29, 2015."
so we read the dates from the files step 2 already downloaded (data/cap_cache).
No internet needed.

Adds to data/cases_clean.csv and data/votes_clean.csv:
    date_argued    first argument date   (YYYY-MM-DD)
    date_reargued  reargument date, if the case was argued twice
    date_decided   decision date
Also writes data/case_dates.csv for every Harvard case (including 1955-1999).
"""
import glob
import json
import re
from datetime import date

import pandas as pd

MONTHS = {m: i for i, m in enumerate(
    ["jan", "feb", "mar", "apr", "may", "jun", "jul", "aug", "sep", "oct", "nov", "dec"], start=1)}
DATE = r"([A-Z][a-z]{2,8}\.?\s+\d{1,2},\s*\d{4})"
ARGUED = re.compile(r"\b(Re)?argued\s+(?:and submitted\s+)?" + DATE, re.I)
DECIDED = re.compile(r"\bDecided\s+" + DATE, re.I)


def to_iso(s):
    """'Jan. 13, 2015' / 'January 13, 2015' / 'Sept. 3, 1999' -> '2015-01-13'"""
    m = re.match(r"([A-Za-z]+)\.?\s+(\d{1,2}),\s*(\d{4})", s.strip())
    if not m:
        return ""
    mon = MONTHS.get(m.group(1)[:3].lower())
    try:
        return date(int(m.group(3)), mon, int(m.group(2))).isoformat() if mon else ""
    except ValueError:
        return ""


def parse_dates(head):
    head = re.sub(r"\s+", " ", head or "")
    argued, reargued = "", ""
    for m in ARGUED.finditer(head):
        d = to_iso(m.group(2))
        if m.group(1) and not reargued:
            reargued = d
        elif not m.group(1) and not argued:
            argued = d
    dm = DECIDED.search(head)
    return argued, reargued, to_iso(dm.group(1)) if dm else ""


if __name__ == "__main__":
    rows = []
    for f in glob.glob("data/cap_cache/case_*.json"):
        try:
            c = json.load(open(f))
        except Exception:
            continue
        a, ra, d = parse_dates((c.get("casebody") or {}).get("head_matter", ""))
        rows.append({"cap_id": c.get("id"), "case_name": c.get("name_abbreviation"),
                     "date_argued": a, "date_reargued": ra,
                     "date_decided": d or str(c.get("decision_date") or "")[:10]})
    dates = pd.DataFrame(rows).drop_duplicates("cap_id")
    dates.to_csv("data/case_dates.csv", index=False)

    # link Harvard cases to our ConvoKit case ids through the opinions table
    ops = pd.read_csv("data/opinions_split.csv", usecols=["case_id", "cap_id", "n_chars"])
    size = ops.groupby("case_id")["n_chars"].sum()
    ops = ops.drop_duplicates("case_id")
    link = ops.merge(dates, on="cap_id", how="left")[["case_id", "date_argued", "date_reargued", "date_decided"]]

    # placeholder records (no real opinion text) carry unreliable dates: leave them blank
    stub = link["case_id"].map(size).fillna(0) < 2000
    link.loc[stub, ["date_argued", "date_reargued", "date_decided"]] = None

    # scan typos: an argued date after the decision (e.g. "2008" misread for "2003").
    # Keep the month and day, take the year from the decision (or the year before), else leave blank.
    def fix_argued(row):
        a, d = row["date_argued"], row["date_decided"]
        if not (isinstance(a, str) and a and isinstance(d, str) and d) or a <= d:
            return a
        for y in (int(d[:4]), int(d[:4]) - 1):
            cand = f"{y}{a[4:]}"
            if cand <= d:
                return cand
        return None
    fixed = link.apply(fix_argued, axis=1)
    n_fixed = int(((fixed != link["date_argued"]) & link["date_argued"].notna()).sum())
    link["date_argued"] = fixed

    for name in ["cases_clean", "votes_clean"]:
        t = pd.read_csv(f"data/{name}.csv")
        t = t.drop(columns=[c for c in ("date_argued", "date_reargued", "date_decided") if c in t.columns])
        t = t.merge(link, on="case_id", how="left")
        t.to_csv(f"data/{name}.csv", index=False)

    cases = pd.read_csv("data/cases_clean.csv")
    print(f"Harvard cases with dates: {len(dates):,} | argued date found: {(dates.date_argued != '').mean():.0%}")
    print(f"Our {len(cases):,} cases: argued date {cases.date_argued.notna().mean():.0%} | "
          f"decided date {cases.date_decided.notna().mean():.0%}")
    print(f"Fixed scan typos in argued dates: {n_fixed} | placeholder records left blank: {int(stub.sum())}")
    bad = (pd.to_datetime(cases.date_decided) < pd.to_datetime(cases.date_argued)).sum()
    print(f"Impossible dates left (decided before argued): {bad}")
    print("Cases with no text from Harvard have no dates yet (mostly the 2010 and 2012 terms).")
