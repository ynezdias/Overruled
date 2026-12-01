"""
Step 2: For each case, get the written opinions from CourtListener:
the majority, every dissent, every concurrence, who wrote it, its text,
and which earlier opinions it cites.

Needs your token in Terminal first:
    export COURTLISTENER_TOKEN="..."

Run:
    .venv/bin/python step2_courtlistener.py

Saves:
    data/cl_cache/<case_id>.json   raw download per case (so reruns skip finished cases)
    data/opinions.csv              one row per written opinion
"""
import os, re, json, time, html
import requests
import pandas as pd

LIMIT = 10          # test on 10 cases first; set to None to do all of them
ONLY_WITH_DISSENTS = False

TOKEN = os.environ.get("COURTLISTENER_TOKEN")
if not TOKEN:
    raise SystemExit('No token found. Run: export COURTLISTENER_TOKEN="your-token"')

API = "https://www.courtlistener.com/api/rest/v4"
S = requests.Session()
S.headers["Authorization"] = f"Token {TOKEN}"
CACHE = "data/cl_cache"
os.makedirs(CACHE, exist_ok=True)


def get(url, params=None):
    """GET with polite pacing and a wait if we hit the rate limit."""
    for attempt in range(5):
        r = S.get(url, params=params, timeout=60)
        if r.status_code == 429:
            wait = int(r.headers.get("Retry-After", 60)) + 1
            print(f"   rate limited, waiting {wait}s...")
            time.sleep(wait)
            continue
        r.raise_for_status()
        time.sleep(0.8)  # stays under 5,000 requests/hour
        return r.json()
    raise RuntimeError(f"Gave up on {url}")


def opinion_kind(code):
    code = (code or "").lower()
    if "dissent" in code:
        return "dissent"
    if "concurrenceinpart" in code:
        return "concur_in_part"
    if "concurrence" in code:
        return "concurrence"
    if code.startswith("010"):
        return "combined"  # everything in one document, not split up
    return "majority"


def clean_text(op):
    raw = op.get("plain_text") or op.get("html_with_citations") or op.get("html") or ""
    raw = re.sub(r"<[^>]+>", " ", raw)
    return re.sub(r"\s+", " ", html.unescape(raw)).strip()


def fetch_case(case_id):
    path = f"{CACHE}/{case_id}.json"
    if os.path.exists(path):
        saved = json.load(open(path))
        if saved.get("found") and sum(len(o["text"]) for o in saved["opinions"]) > 2000:
            return saved  # good copy already downloaded

    year, docket = case_id.split("_", 1)
    res = get(f"{API}/search/", {"type": "o", "court": "scotus", "docket_number": docket})
    hits = [h for h in res.get("results", [])
            if (h.get("dateFiled") or "0000")[:4] >= year]
    out = {"case_id": case_id, "found": False}
    for hit in hits[:4]:
        cluster = get(f"{API}/clusters/{hit['cluster_id']}/")
        ops = []
        for op_url in cluster.get("sub_opinions", []):
            op = get(op_url)
            ops.append({
                "opinion_id": op.get("id"),
                "type_code": op.get("type"),
                "author": op.get("author_str") or "",
                "author_id": (op.get("author") or "").rstrip("/").split("/")[-1],
                "text": clean_text(op),
                "cites": [u.rstrip("/").split("/")[-1] for u in op.get("opinions_cited", [])],
            })
        if sum(len(o["text"]) for o in ops) > 2000:  # skip stub records
            out = {"case_id": case_id, "found": True,
                   "cluster_id": hit["cluster_id"], "case_name": hit.get("caseName"),
                   "date_filed": hit.get("dateFiled"), "opinions": ops}
            break
    json.dump(out, open(path, "w"))
    return out


cases = pd.read_csv("data/cases_clean.csv")
if ONLY_WITH_DISSENTS:
    cases = cases[cases["n_dissents"] >= 1]
ids = cases["case_id"].tolist()[:LIMIT] if LIMIT else cases["case_id"].tolist()

rows, missing = [], []
for i, cid in enumerate(ids, 1):
    print(f"[{i}/{len(ids)}] {cid}")
    try:
        d = fetch_case(cid)
    except Exception as e:
        print("   error:", e)
        missing.append(cid)
        continue
    if not d["found"]:
        missing.append(cid)
        continue
    split = [o for o in d["opinions"] if not (o["type_code"] or "").startswith("010")]
    use = split if split else d["opinions"]
    for op in use:
        kind = opinion_kind(op["type_code"])
        if kind == "combined":
            kind = "majority"
        rows.append({
            "case_id": cid, "cluster_id": d["cluster_id"], "case_name": d["case_name"],
            "date_filed": d["date_filed"], "opinion_id": op["opinion_id"],
            "kind": kind, "type_code": op["type_code"],
            "author": op["author"], "author_id": op["author_id"],
            "n_chars": len(op["text"]), "cites": ";".join(op["cites"]),
            "text": op["text"],
        })

ops = pd.DataFrame(rows)
ops.to_csv("data/opinions.csv", index=False)

print(f"\nDone. {len(ids) - len(missing)}/{len(ids)} cases found, {len(ops)} opinions saved.")
if missing:
    print("Not found:", missing)
if len(ops):
    has_diss = set(ops.loc[ops["kind"] == "dissent", "case_id"])
    should = set(cases.loc[cases["n_dissents"] >= 1, "case_id"]) & set(ids)
    gap = sorted(should - has_diss)
    print(f"\nCases with dissent votes but no dissent text: {len(gap)}", gap[:20])
    print("\nOpinion kinds:")
    print(ops["kind"].value_counts())
    print("\nSample:")
    print(ops[["case_name", "kind", "author", "n_chars"]].head(15).to_string())
