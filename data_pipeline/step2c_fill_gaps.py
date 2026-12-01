"""
Step 2c: fill the gaps from step 2.
- Cases Harvard has but without docket numbers (most of 2013-2017)
- Cases where Harvard only has a near-empty placeholder (some 2010-2013)

How: the Supreme Court Database (SCDB) lists each docket's official citations,
e.g. 13-1067 -> "135 S. Ct. 1234". We look that citation up in Harvard's
Supreme Court Reporter volumes and download the full case.

Run:  .venv/bin/python step2c_fill_gaps.py
Writes data/opinions_all.csv and data/citations_all.csv (step 2 output + the filled gaps)
"""
import os, io, re, json, time, zipfile
import requests
import pandas as pd

B = "https://static.case.law"
CACHE = "data/cap_cache"
SCDB_URL = "https://scdb.la.psu.edu/?jet_download=1b908bd1a2af99429c8075f022a612c40c2eaafd"  # 2026 Release 01, case-centered, by docket
S = requests.Session()

# reuse helpers from step 2
from step2_cap import get_json, who_wrote, kind_of  # noqa: E402  (step2_cap only runs its main part when executed directly)


def norm(cite):
    return re.sub(r"[\s.]", "", str(cite or "")).lower()   # "135 S. Ct. 1234" -> "135sct1234"


# ---- 1-3. docket -> S. Ct. citation (from the Supreme Court Database, saved in data/scdb_cites.csv) ----
cases = pd.read_csv("data/cases_clean.csv")
ops = pd.read_csv("data/opinions.csv")
cites = pd.read_csv("data/citations.csv")
size = ops.groupby("case_id")["n_chars"].sum()
need = [c for c in cases["case_id"] if size.get(c, 0) < 2000]
scdb = pd.read_csv("data/scdb_cites.csv" if os.path.exists("data/scdb_cites.csv") else "scdb_cites.txt", sep="|", dtype=str)
lookup = {r.case_id: norm(r.sctCite) for r in scdb.itertuples() if r.case_id in set(need) and pd.notna(r.sctCite)}
print(f"Cases needing text: {len(need)} | with an S. Ct. citation: {len(lookup)}")

# ---- 4. find those citations in Harvard's S. Ct. volumes ----
by_cite = {}
vols = get_json(f"{B}/s-ct/VolumesMetadata.json", "s-ct_volumes.json")
for v in vols:
    folder = v["volume_folder"]
    for e in get_json(f"{B}/s-ct/{folder}/CasesMetadata.json", f"s-ct_{folder}_cases.json"):
        for c in e.get("citations", []):
            n = norm(c.get("cite"))
            size_e = (e.get("analysis") or {}).get("char_count", 0)
            if n not in by_cite or size_e > by_cite[n]["size"]:
                by_cite[n] = {"folder": folder, "file": e["file_name"], "size": size_e}

# ---- 5. download and add ----
new_ops, new_cites, still_missing = [], [], []
for i, (cid, cite) in enumerate(lookup.items(), 1):
    hit = by_cite.get(cite)
    if not hit or hit["size"] < 2000:
        still_missing.append(cid)
        continue
    if i % 50 == 0:
        print(f"   {i}/{len(lookup)}")
    case = get_json(f"{B}/s-ct/{hit['folder']}/cases/{hit['file']}.json",
                    f"case_s-ct_{hit['folder']}_{hit['file']}.json")
    official = next((c["cite"] for c in case.get("citations", []) if c.get("type") == "official"), "")
    for idx, op in enumerate(case.get("casebody", {}).get("opinions", [])):
        text = op.get("text") or ""
        new_ops.append({
            "case_id": cid, "cap_id": case["id"], "case_name": case.get("name_abbreviation"),
            "decision_date": case.get("decision_date"), "cite": official,
            "opinion_index": idx, "kind": kind_of(op.get("type")), "cap_type": op.get("type"),
            "author_raw": op.get("author"), "author": who_wrote(op.get("author"), text),
            "n_chars": len(text), "text": text,
        })
    for c in case.get("cites_to", []):
        new_cites.append({
            "case_id": cid, "cap_id": case["id"], "opinion_index": c.get("opinion_index"),
            "cited": c.get("cite"), "cited_cap_ids": ";".join(map(str, c.get("case_ids", []))),
            "cited_year": c.get("year"), "category": c.get("category"),
            "pin_cites": json.dumps(c.get("pin_cites", [])),
        })

filled = {r["case_id"] for r in new_ops}
ops_all = pd.concat([ops[~ops["case_id"].isin(filled)], pd.DataFrame(new_ops)], ignore_index=True)
cites_all = pd.concat([cites[~cites["case_id"].isin(filled)], pd.DataFrame(new_cites)], ignore_index=True)
ops_all.to_csv("data/opinions_all.csv", index=False)
cites_all.to_csv("data/citations_all.csv", index=False)

good = ops_all.groupby("case_id")["n_chars"].sum()
print(f"\nFilled: {len(filled)} cases")
print(f"Cases with full text now: {(good >= 2000).sum():,} / {len(cases):,}")
left = sorted(set(cases["case_id"]) - set(good[good >= 2000].index))
print(f"Still missing: {len(left)}")
print(pd.Series([x[:4] for x in left]).value_counts().sort_index().to_string() if left else "")
