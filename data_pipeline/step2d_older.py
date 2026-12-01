"""
Step 2d: older Supreme Court opinions, 1955-1999, from Harvard's U.S. Reports.
These are the dissents that have had decades to be vindicated (or not).
We take every full opinion (skipping one-line orders), not just cases with transcripts.

Run:  .venv/bin/python step2d_older.py
Saves data/opinions_older.csv and data/citations_older.csv
"""
import re, json
import pandas as pd
from step2_cap import get_json, kind_of

B = "https://static.case.law"
FIRST, LAST = 1955, 1999
MIN_CHARS = 3000   # skip short orders

AUTHOR = re.compile(r"(?:Chief\s+)?(?:Justice|JUSTICE)\s+([A-Z][A-Za-z’']+)")


def who_wrote(author, text):
    probe = f"{author or ''} {(text or '')[:300]}"
    if re.search(r"per curiam", probe, re.I):
        return "Per Curiam"
    m = AUTHOR.search(author or "") or AUTHOR.search((text or "")[:300])
    if m and m.group(1).upper() not in ("THE", "CHIEF"):
        return m.group(1).replace("’", "'").title()
    return ""


vols = get_json(f"{B}/us/VolumesMetadata.json", "us_volumes.json")
vols = [v for v in vols if (v.get("start_year") or 0) <= LAST and (v.get("end_year") or 0) >= FIRST]
vols.sort(key=lambda v: int(re.sub(r"\D", "", v["volume_folder"]) or 0))
print(f"U.S. Reports volumes for {FIRST}-{LAST}: {len(vols)}")

op_rows, cite_rows = [], []
for vi, v in enumerate(vols, 1):
    folder = v["volume_folder"]
    meta = get_json(f"{B}/us/{folder}/CasesMetadata.json", f"us_{folder}_cases.json")
    keep = [e for e in meta
            if (e.get("analysis") or {}).get("char_count", 0) >= MIN_CHARS
            and FIRST <= int((e.get("decision_date") or "0")[:4] or 0) <= LAST]
    print(f"[{vi}/{len(vols)}] vol {folder}: {len(keep)} opinions to get")
    for e in keep:
        case = get_json(f"{B}/us/{folder}/cases/{e['file_name']}.json", f"case_us_{folder}_{e['file_name']}.json")
        official = next((c["cite"] for c in case.get("citations", []) if c.get("type") == "official"), "")
        for idx, op in enumerate(case.get("casebody", {}).get("opinions", [])):
            text = op.get("text") or ""
            op_rows.append({
                "case_id": f"cap_{case['id']}", "cap_id": case["id"],
                "case_name": case.get("name_abbreviation"), "decision_date": case.get("decision_date"),
                "cite": official, "opinion_index": idx, "kind": kind_of(op.get("type")),
                "cap_type": op.get("type"), "author_raw": op.get("author"),
                "author": who_wrote(op.get("author"), text), "n_chars": len(text), "text": text,
            })
        for c in case.get("cites_to", []):
            cite_rows.append({
                "case_id": f"cap_{case['id']}", "cap_id": case["id"], "opinion_index": c.get("opinion_index"),
                "cited": c.get("cite"), "cited_cap_ids": ";".join(map(str, c.get("case_ids", []))),
                "cited_year": c.get("year"), "category": c.get("category"),
                "pin_cites": json.dumps(c.get("pin_cites", [])),
            })

ops = pd.DataFrame(op_rows)
ops.to_csv("data/opinions_older.csv", index=False)
pd.DataFrame(cite_rows).to_csv("data/citations_older.csv", index=False)
print(f"\nDone. {ops['cap_id'].nunique():,} cases, {len(ops):,} opinions")
print(ops["kind"].value_counts().to_string())
print("\nDissents by decade:")
d = ops[ops["kind"].str.contains("dissent")]
print(d["decision_date"].str[:3].add("0s").value_counts().sort_index().to_string())
print("\nAuthor not identified:", (ops["author"] == "").sum(), "of", len(ops))
