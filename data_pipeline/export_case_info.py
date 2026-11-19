"""
For every case: the question it decided and the Court's holding, quoted from the majority opinion.
Writes data/case_info.json  {case_id: {"q": question, "h": holding}}
"""
import re, json
import pandas as pd

import sys, os
# run per file to keep each run short:  python export_case_info.py data/opinions_split.csv
SRC = sys.argv[1:] or ["data/opinions_split.csv", "data/opinions_older_split.csv"]
ops = pd.concat([pd.read_csv(f, usecols=["case_id", "kind", "text"]) for f in SRC], ignore_index=True)
maj = ops[ops["kind"] == "majority"].copy()
maj["text"] = maj["text"].fillna("").astype(str)
maj["n"] = maj["text"].str.len()
maj = maj.sort_values("n", ascending=False).drop_duplicates("case_id")

Q = re.compile(r"[^.]*?\b(?:questions? (?:presented )?(?:in this case )?(?:is|are)\s+whether|presents? (?:the|a) question|to decide whether|to determine whether|to consider whether|we (?:must )?(?:decide|consider|address|determine) whether|granted certiorari to (?:consider|decide|resolve|determine))\b[^.]*\.", re.I)
H = re.compile(r"[^.]*?\b(?:we (?:now |therefore |thus )?hold that|we conclude that|we hold)\b[^.]*\.", re.I)


def clean(t):
    t = re.sub(r"\*\d+\s*", "", t)
    return re.sub(r"\s+", " ", t)


def first(pat, t):
    m = pat.search(t)
    if not m:
        return ""
    s = m.group(0).strip()
    s = re.sub(r"^[^A-Z]*", "", s)          # start at a capital letter
    return s[:320] + ("…" if len(s) > 320 else "")


out = {}
for r in maj.itertuples():
    t = clean(r.text[:40000])
    q = first(Q, t[:8000])
    if not q:   # fall back to the opening sentence after "delivered the opinion of the Court."
        m = re.search(r"opinion of the Court\.?\s*(?:\[?\*?\d*\]?\s*)?([A-Z][^.]{40,320}\.)", t[:3000])
        q = m.group(1) if m else ""
    h = first(H, t)
    if q or h:
        out[r.case_id] = {"q": q, "h": h}

# merge with what earlier runs saved (the first file in run_all.sh starts fresh)
FRESH = SRC == ["data/opinions_split.csv"]
if os.path.exists("data/case_info.json") and not FRESH:
    prev = json.load(open("data/case_info.json")); prev.update(out); out_all = prev
else:
    out_all = out
json.dump(out_all, open("data/case_info.json", "w"), ensure_ascii=False, separators=(",", ":"))
print(f"cases: {len(maj):,} | with question: {sum(bool(v['q']) for v in out.values()):,} | with holding: {sum(bool(v['h']) for v in out.values()):,}")
