"""
Step 3: vindication labels.

A dissent is "vindicated" when a LATER MAJORITY opinion cites it. Lawyers mark
these citations the same way every time, e.g.
    Smith v. Jones, 540 U.S. 1, 20 (2004) (Stevens, J., dissenting)
So we scan every majority opinion for "(Name, J., dissenting)", find the case
citation just before it, and credit that dissent.

Reads  data/opinions_split.csv (+ data/opinions_older_split.csv if it exists)
Writes data/vindication_hits.csv  one row per time a majority cited a dissent
       data/dissent_labels.csv    one row per dissent, with its label
"""
import os, re
import pandas as pd

MIN_GAP = 2   # citing case must come at least this many years later (skips same-term companion cases)

# ---------- load all opinions ----------
parts = [pd.read_csv("data/opinions_split.csv")]
if os.path.exists("data/opinions_older_split.csv"):
    parts.append(pd.read_csv("data/opinions_older_split.csv"))
ops = pd.concat(parts, ignore_index=True)
ops["text"] = ops["text"].fillna("").astype(str)
ops["year"] = pd.to_numeric(ops["decision_date"].astype(str).str[:4], errors="coerce")
ops["opinion_key"] = ops["case_id"].astype(str) + "#" + ops.groupby("case_id").cumcount().astype(str)
print(f"Opinions loaded: {len(ops):,} from {ops['case_id'].nunique():,} cases "
      f"({int(ops['year'].min())}-{int(ops['year'].max())})")


def norm(c):
    """'540 U. S. 1' / '540 U.S. 1' / '124 S.Ct. 5' -> '540us1' / '124sct5'"""
    return re.sub(r"[\s.]", "", str(c)).lower()


# ---------- every case can be cited by its U.S. or S. Ct. number ----------
cite_to_case = {}
for cid, cite in ops[["case_id", "cite"]].drop_duplicates().itertuples(index=False):
    if pd.notna(cite) and cite:
        cite_to_case[norm(cite)] = cid
if os.path.exists("data/scdb_cites.csv"):   # extra U.S. numbers for cases we got from S. Ct.
    sc = pd.read_csv("data/scdb_cites.csv", sep="|", dtype=str)
    for r in sc.itertuples():
        for c in (r.usCite, r.sctCite):
            if isinstance(c, str) and c:
                cite_to_case.setdefault(norm(c), r.case_id)

# ---------- short cites: "Grady, 495 U. S., at 526" -> look up by volume + first word of the case name ----------
by_volume = {}
for cid, name, cite in ops[["case_id", "case_name", "cite"]].drop_duplicates("case_id").itertuples(index=False):
    m = re.match(r"(\d{1,3})\s+U\.\s?S\.", str(cite))
    if m:
        by_volume.setdefault(m.group(1), []).append((cid, str(name)))
if os.path.exists("data/scdb_cites.csv"):
    for r in pd.read_csv("data/scdb_cites.csv", sep="|", dtype=str).itertuples():
        m = re.match(r"(\d{1,3})\s+U\.\s?S\.", str(r.usCite))
        if m:
            nm = ops.loc[ops["case_id"] == r.case_id, "case_name"]
            if len(nm):
                by_volume.setdefault(m.group(1), []).append((r.case_id, str(nm.iloc[0])))
SHORT = re.compile(r"([A-Z][A-Za-z’'\-]+)(?: v\. [A-Za-z’'\-]+)?,\s+(\d{1,3})\s+U\.\s?S\.,?\s+at\s+\d")


def short_cite_case(window):
    """'... Grady, 495 U. S., at 526' -> our case_id for Grady v. Corbin, or None"""
    hits = list(SHORT.finditer(window))
    if not hits:
        return None, None
    name, vol = hits[-1].group(1), hits[-1].group(2)
    for cid, full in by_volume.get(vol, []):
        if full.lower().startswith(name.lower()) or f" {name.lower()} " in f" {full.lower()} ":
            return cid, f"{name}, {vol} U. S."
    return None, None


# ---------- find "(Name, J., dissenting)" in majority opinions ----------
DISSENT_TAG = re.compile(r"\(\s*([A-Z][A-Za-z’'\-]+),\s*(?:C\.\s*)?J\.\s*,\s*dissenting(?: in part)?\s*\)")
CITE = re.compile(r"(\d{1,3})\s+(U\.\s?S\.|S\.\s?Ct\.)\s+(\d{1,4})")
AGREE = re.compile(r"\b(correctly|rightly|persuasive|we agree|as Justice \w+ (?:explained|observed|noted|recognized|wrote)|"
                   r"overrule|overruled|wrongly decided|was wrong|should be|we now|adopt)\b", re.I)
DISAGREE = re.compile(r"\b(unpersuasive|we disagree|we reject|rejected the|mistaken|not persuaded)\b", re.I)

majorities = ops[ops["kind"] == "majority"]
hits = []
ORDER = re.compile(r"certiorari denied|petition for (?:a )?writ of certiorari .{0,40}denied|motion .{0,60}denied", re.I)


def quote_at(t, start, end):
    """the sentence(s) around one citation, ending right after the '(X, J., dissenting)' tag"""
    w = t[max(0, start - 380): end]
    m = re.search(r"(?<=[.;:?”\"]) (?=[A-Z“\"])", w[:200])   # begin at a sentence start if one is near
    if m:
        w = w[m.end():]
    return ("… " if start - 380 > 0 and not m else "") + re.sub(r"\s+", " ", w).strip()


for r in majorities.itertuples():
    t = r.text
    # skip short orders (e.g. "Certiorari denied. Mr. Justice Douglas would grant...")
    if len(t) < 3000 or ORDER.search(t[:600]):
        continue
    for m in DISSENT_TAG.finditer(t):
        window = t[max(0, m.start() - 160): m.start()]
        cites = list(CITE.finditer(window))
        short_case, cited = None, None
        if cites:
            c = cites[-1]
            # a short cite closer to the tag than the last full cite wins ("…, 495 U. S., at 526 (Scalia, J., dissenting)")
            sc_case, sc_label = short_cite_case(window[c.end():])
            if sc_case:
                short_case, cited = sc_case, sc_label
            else:
                cited = f"{c.group(1)} {c.group(2)} {c.group(3)}"
        else:
            short_case, cited = short_cite_case(window)
            if not short_case:
                continue       # e.g. "supra" cites without a volume; skipped for now
        ctx = t[max(0, m.start() - 400): m.end() + 200]
        hits.append({
            "citing_case": r.case_id, "citing_name": r.case_name, "citing_year": r.year,
            "cited_cite": cited, "cited_case": short_case or cite_to_case.get(norm(cited)),
            "dissent_author": m.group(1).replace("’", "'"),
            "agree_cue": bool(AGREE.search(ctx)), "disagree_cue": bool(DISAGREE.search(ctx)),
            "context": re.sub(r"\s+", " ", ctx),
            "quote": quote_at(t, m.start(), m.end()),
        })
hits = pd.DataFrame(hits)
print(f"\nMajority citations to a dissent: {len(hits):,}")
print(f"  ...pointing at a case in our data: {hits['cited_case'].notna().sum():,}")

# ---------- attach each hit to the specific dissent ----------
dissents = ops[ops["kind"].str.contains("dissent", na=False)].copy()
dissents["author_key"] = dissents["author"].fillna("").str.lower().str.replace("’", "'")
case_year = ops.groupby("case_id")["year"].min()

def match(h):
    if pd.isna(h["cited_case"]):
        return None
    cand = dissents[(dissents["case_id"] == h["cited_case"]) &
                    (dissents["author_key"] == h["dissent_author"].lower())]
    return cand["opinion_key"].iloc[0] if len(cand) else None

hits["dissent_key"] = hits.apply(match, axis=1)
hits["cited_year"] = hits["cited_case"].map(case_year)
# a case citing its own dissent doesn't count; the citing case must come later
hits = hits[(hits["citing_case"] != hits["cited_case"])]
hits["years_later"] = hits["citing_year"] - hits["cited_year"]
hits.to_csv("data/vindication_hits.csv", index=False)

# ---------- one label per dissent ----------
good = hits[hits["dissent_key"].notna() & (hits["years_later"] >= MIN_GAP)]
agg = good.groupby("dissent_key").agg(
    n_majority_cites=("citing_case", "nunique"),
    first_cited_year=("citing_year", "min"),
    n_agree_cues=("agree_cue", "sum"),
    n_disagree_cues=("disagree_cue", "sum"),
)
dissents["author"] = dissents["author"].fillna("").str.title()
labels = dissents.set_index("opinion_key")[["case_id", "case_name", "year", "author", "kind", "n_chars"]].join(agg)
labels["n_majority_cites"] = labels["n_majority_cites"].fillna(0).astype(int)
labels["vindicated"] = (labels["n_majority_cites"] >= 1).astype(int)
labels["years_to_vindication"] = labels["first_cited_year"] - labels["year"]
labels["years_of_follow_up"] = int(ops["year"].max()) - labels["year"]
labels.reset_index().to_csv("data/dissent_labels.csv", index=False)

# ---------- report ----------
print(f"Matched to a specific dissent: {good['dissent_key'].nunique():,} dissents")
print(f"\nDissents: {len(labels):,} | vindicated (cited by a later majority): "
      f"{labels['vindicated'].sum():,} ({labels['vindicated'].mean():.1%})")
print("\nShare vindicated, by decade written:")
print(labels.groupby((labels["year"] // 10 * 10).astype("Int64"))["vindicated"].agg(["count", "mean"]).round(3).to_string())
print("\nMost-cited dissents:")
top = labels.sort_values("n_majority_cites", ascending=False).head(15)
print(top[["case_name", "year", "author", "n_majority_cites", "years_to_vindication", "n_agree_cues"]].to_string())
print("\nYears from dissent to first majority citation:")
print(labels.loc[labels["vindicated"] == 1, "years_to_vindication"].describe().round(1).to_string())
