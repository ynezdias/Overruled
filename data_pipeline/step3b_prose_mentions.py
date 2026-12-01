"""
Step 3b: find later majority opinions that discuss a dissent IN PROSE, which the
citation-format matcher in step 3 misses. Example (Lawrence v. Texas, 2003):
    "In his dissenting opinion in Bowers Justice Stevens came to these conclusions..."

For every mention of "dissent" in a majority opinion, we look in the surrounding text
for (1) a justice's name and (2) the short name of an earlier case where that justice dissented.
These are CANDIDATES for labeling, not confirmed adoptions.

Writes data/prose_mentions.csv
"""
import re
import pandas as pd

MIN_GAP = 2
WIN = 300

ops = pd.concat([pd.read_csv("data/opinions_split.csv", usecols=["case_id", "case_name", "decision_date", "kind", "text"]),
                 pd.read_csv("data/opinions_older_split.csv", usecols=["case_id", "case_name", "decision_date", "kind", "text"])],
                ignore_index=True)
ops["year"] = pd.to_numeric(ops["decision_date"].astype(str).str[:4], errors="coerce")
L = pd.read_csv("data/dissent_labels.csv")
L["author"] = L["author"].fillna("").astype(str).str.title()
H = pd.read_csv("data/vindication_hits.csv")
already = set(zip(H["citing_case"], H["dissent_key"].astype(str)))

GENERIC = {"justice", "court", "congress", "constitution", "government", "commission", "secretary", "union", "school",
           "labor", "bank", "company", "corporation", "inc", "co", "mr", "chief", "department", "district", "court's",
           "united", "states", "state", "people", "commonwealth", "in", "re", "ex", "parte", "city", "county", "board", "the", "national", "american", "federal"}


def short_names(case_name):
    """'Bowers v. Hardwick' -> {'Bowers', 'Hardwick'}; 'United States v. Dixon' -> {'Dixon'}"""
    parts = re.split(r"\s+v\.\s+", str(case_name))
    out = set()
    for p in parts[:2]:
        w = [x for x in re.findall(r"[A-Z][A-Za-z'’\-]+", p) if x.lower() not in GENERIC]
        if w:
            out.add(w[0])
    return out


# index: short name -> list of (case_id, year, {author: opinion_key})
idx = {}
for cid, g in L.groupby("case_id"):
    authors = {a: k for a, k in zip(g["author"], g["opinion_key"]) if a}
    for nm in short_names(g["case_name"].iloc[0]):
        idx.setdefault(nm, []).append((cid, int(g["year"].iloc[0]), authors, g["case_name"].iloc[0]))
JUSTICES = sorted({a for a in L["author"] if a and a not in ("Per Curiam",)}, key=len, reverse=True)
J_RE = re.compile(r"\b(" + "|".join(re.escape(j) for j in JUSTICES) + r")\b", re.I)
NAME_RE = re.compile(r"\b(" + "|".join(re.escape(n) for n in sorted(idx, key=len, reverse=True)) + r")\b")
DISSENT_RE = re.compile(r"dissent(?:ing|er|ers|s)?\b", re.I)
TAG_RE = re.compile(r"\([^()]{0,40},\s*(?:C\.\s*)?J\.\s*,\s*dissenting")   # already handled by step 3

from collections import Counter
name_freq = Counter(nm for nm, lst in idx.items() for _ in lst)


def sentence_at(t, i):
    a = max(t.rfind(". ", 0, i), t.rfind("; ", 0, i), i - 450)
    b = t.find(". ", i)
    b = min(b if b != -1 else len(t), i + 450)
    return t[a + 2 if a >= 0 else 0: b + 1]


rows = []
maj = ops[(ops["kind"] == "majority") & ops["text"].notna()]
for r in maj.itertuples():
    t = r.text
    if len(t) < 3000:
        continue
    for m in DISSENT_RE.finditer(t):
        if TAG_RE.search(t[max(0, m.start() - 60): m.end() + 5]):
            continue                                  # standard citation form: step 3 covers it
        sent = sentence_at(t, m.start())
        # skip dissent headers and notations that leaked into the majority text
        if re.search(r"\bjoins?,?\s+dissenting\b|\bdissents?\.\s|\bdissent(?:s|ed)? from\b.{0,40}\b(?:denial|order)", sent, re.I):
            continue
        judges = {x.group(1).title() for x in J_RE.finditer(sent)}
        if not judges:
            continue
        for nm in {x.group(1) for x in NAME_RE.finditer(sent)}:
            for cid, yr, authors, cname in idx[nm]:
                if cid == r.case_id or not (r.year - yr >= MIN_GAP):
                    continue
                # common names (e.g. "Williams") count only when the full "X v. Y" name is there
                if name_freq[nm] > 2 and cname.split(",")[0][:25] not in sent:
                    continue
                for a in (judges & set(authors)) - {nm}:
                    key = authors[a]
                    ctx_i = t.find(sent)
                    rows.append({
                        "citing_case": r.case_id, "citing_name": r.case_name, "citing_year": int(r.year),
                        "cited_case": cid, "cited_name": cname, "dissent_author": a, "dissent_key": key,
                        "years_later": int(r.year - yr),
                        "also_in_citation_matches": (r.case_id, key) in already,
                        "passage": re.sub(r"\s+", " ", t[max(0, ctx_i - 350): ctx_i + len(sent) + 250]).strip(),
                        "sentence": re.sub(r"\s+", " ", sent).strip(),
                    })

P = pd.DataFrame(rows).drop_duplicates(["citing_case", "dissent_key"])
P.to_csv("data/prose_mentions.csv", index=False)
new = P[~P["also_in_citation_matches"]]
print(f"prose mentions: {len(P):,} (new, not found by citation matching: {len(new):,}) | dissents involved: {new['dissent_key'].nunique():,}")
for name in ["Bowers", "Grady", "Stanford", "Metro Broadcasting", "Poe"]:
    s = P[P["cited_name"].str.startswith(name)]
    for x in s.head(3).itertuples():
        print(f"  {x.cited_name} ({x.dissent_author}) -> {x.citing_name} {x.citing_year} | new={not x.also_in_citation_matches}")
