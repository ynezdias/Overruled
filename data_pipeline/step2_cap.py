"""
Step 2 (Harvard version): get the written opinions + citations for our cases
from the Caselaw Access Project. Free, no token, no rate limit.

Uses two reporters to cover 2000-2018:
    us   = United States Reports   (through 2014)
    s-ct = Supreme Court Reporter  (2013-2020)

Run:
    .venv/bin/python step2_cap.py

Saves:
    data/cap_cache/...      raw downloads (reruns skip anything already saved)
    data/opinions.csv       one row per written opinion (majority, dissent, concurrence...)
    data/citations.csv      one row per citation: which of our cases cites which case
"""
import os, re, json, time
import requests
import pandas as pd

B = "https://static.case.law"
CACHE = "data/cap_cache"
os.makedirs(CACHE, exist_ok=True)
S = requests.Session()

JUSTICES = ["Rehnquist", "Stevens", "O'Connor", "O’Connor", "Scalia", "Kennedy", "Souter",
            "Thomas", "Ginsburg", "Breyer", "Roberts", "Alito", "Sotomayor", "Kagan",
            "Gorsuch", "Kavanaugh"]


def get_json(url, cache_name):
    path = f"{CACHE}/{cache_name}"
    if os.path.exists(path):
        return json.load(open(path))
    for attempt in range(4):
        try:
            r = S.get(url, timeout=60)
            r.raise_for_status()
            data = r.json()
            json.dump(data, open(path, "w"))
            time.sleep(0.2)
            return data
        except Exception as e:
            print(f"   retry {attempt + 1} for {url}: {e}")
            time.sleep(5)
    raise RuntimeError(f"Could not download {url}")


def dockets_in(text):
    """'Nos. 99-1687 and 99-1728' -> {'99-1687', '99-1728'}"""
    return set(re.findall(r"\b\d{2,3}-\d{1,5}\b", text or ""))


def who_wrote(author, text):
    probe = (author or "") + " " + (text or "")[:300]
    if re.search(r"per curiam", probe, re.I):
        return "Per Curiam"
    for name in JUSTICES:
        if name.lower() in probe.lower():
            return name.replace("’", "'")
    return ""


def kind_of(t):
    t = (t or "").lower()
    if "dissent" in t and "concur" in t:
        return "concur_and_dissent"
    if "dissent" in t:
        return "dissent"
    if "concur" in t:
        return "concurrence"
    return "majority" if t in ("majority", "") else t


if __name__ == "__main__":
    # ---- 1. which of our cases do we need? ----
    cases = pd.read_csv("data/cases_clean.csv")
    want = {cid.split("_", 1)[1]: cid for cid in cases["case_id"]}   # docket -> our case_id
    print(f"Looking for {len(want):,} cases")

    # ---- 2. scan the volume lists of both reporters (2000-2019) ----
    found = {}   # docket -> best matching case entry
    for rep in ["us", "s-ct"]:
        vols = get_json(f"{B}/{rep}/VolumesMetadata.json", f"{rep}_volumes.json")
        vols = [v for v in vols if (v.get("end_year") or 0) >= 2000 and (v.get("start_year") or 9999) <= 2020]
        print(f"{rep}: scanning {len(vols)} volumes")
        for v in vols:
            folder = v["volume_folder"]
            meta = get_json(f"{B}/{rep}/{folder}/CasesMetadata.json", f"{rep}_{folder}_cases.json")
            for entry in meta:
                size = (entry.get("analysis") or {}).get("char_count", 0)
                for d in dockets_in(entry.get("docket_number")) & set(want):
                    best = found.get(d)
                    # keep the fullest version (skips one-line orders); prefer U.S. Reports on ties
                    if best is None or size > best["size"] * 1.2:
                        found[d] = {"rep": rep, "folder": folder, "file": entry["file_name"],
                                    "size": size, "cap_id": entry["id"]}

    print(f"\nMatched {len(found):,} / {len(want):,} cases. Downloading full text...")

    # ---- 3. download each matched case and pull out opinions + citations ----
    op_rows, cite_rows = [], []
    for i, (d, hit) in enumerate(sorted(found.items()), 1):
        if i % 100 == 0:
            print(f"   {i}/{len(found)}")
        case = get_json(f"{B}/{hit['rep']}/{hit['folder']}/cases/{hit['file']}.json",
                        f"case_{hit['rep']}_{hit['folder']}_{hit['file']}.json")
        our_id = want[d]
        official = next((c["cite"] for c in case.get("citations", []) if c.get("type") == "official"), "")
        for idx, op in enumerate(case.get("casebody", {}).get("opinions", [])):
            text = op.get("text") or ""
            op_rows.append({
                "case_id": our_id, "cap_id": case["id"], "case_name": case.get("name_abbreviation"),
                "decision_date": case.get("decision_date"), "cite": official,
                "opinion_index": idx, "kind": kind_of(op.get("type")), "cap_type": op.get("type"),
                "author_raw": op.get("author"), "author": who_wrote(op.get("author"), text),
                "n_chars": len(text), "text": text,
            })
        for c in case.get("cites_to", []):
            cite_rows.append({
                "case_id": our_id, "cap_id": case["id"], "opinion_index": c.get("opinion_index"),
                "cited": c.get("cite"), "cited_cap_ids": ";".join(map(str, c.get("case_ids", []))),
                "cited_year": c.get("year"), "category": c.get("category"),
                "pin_cites": json.dumps(c.get("pin_cites", [])),
            })

    ops = pd.DataFrame(op_rows)
    cites = pd.DataFrame(cite_rows)
    ops.to_csv("data/opinions.csv", index=False)
    cites.to_csv("data/citations.csv", index=False)

    # ---- 4. checks ----
    print(f"\nDone. {ops['case_id'].nunique():,} cases, {len(ops):,} opinions, {len(cites):,} citations")
    print("\nOpinion kinds:")
    print(ops["kind"].value_counts())

    missing = sorted(set(want.values()) - set(ops["case_id"]))
    print(f"\nCases not found: {len(missing)}")
    print(pd.Series([m[:4] for m in missing]).value_counts().sort_index().to_string() if missing else "")

    has_diss = set(ops.loc[ops["kind"].str.contains("dissent"), "case_id"])
    should = set(cases.loc[cases["n_dissents"] >= 1, "case_id"]) & set(ops["case_id"])
    gap = sorted(should - has_diss)
    print(f"\nCases with dissent votes but no dissent text: {len(gap)} of {len(should)}", gap[:15])

    print("\nAuthor not identified:", (ops["author"] == "").sum(), "of", len(ops))
    print("\nSample:")
    print(ops[["case_name", "kind", "author", "n_chars"]].head(12).to_string())
