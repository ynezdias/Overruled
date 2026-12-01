"""
Build data/search_index.json for the chat-style Dissent Explorer:
for every dissent, its key terms (TF-IDF) and a short excerpt, so the page can
find past dissents similar to a case someone describes.
"""
import re, json, math
from collections import Counter
import pandas as pd

parts = [pd.read_csv("data/opinions_split.csv"), pd.read_csv("data/opinions_older_split.csv")]
ops = pd.concat(parts, ignore_index=True)
ops["text"] = ops["text"].fillna("").astype(str)
ops["opinion_key"] = ops["case_id"].astype(str) + "#" + ops.groupby("case_id").cumcount().astype(str)
L = pd.read_csv("data/dissent_labels.csv")
D = L.merge(ops[["opinion_key", "text"]], on="opinion_key", how="left")
D["text"] = D["text"].fillna("")

STOP = set("""a about above after again against all also although am an and any are as at be because been before being below
between both but by can could did do does doing down during each either else even ever every few for from further had has have
having he her here hers him his how however i if in into is it its itself just least less like may me might more most much must
my neither no nor not now of off often on once only or other otherwise our out over own per perhaps rather same see shall she
should since so some such than that the their them then there these they this those though through thus to too under until up
upon us very was we were what when where whether which while who whom whose why will with within without would yet you your
court courts justice justices opinion opinions case cases majority dissent dissenting dissents concurring concur judgment
held hold holds holding decision decisions question questions issue issues today view views reason reasons reasoning argue
argues argued argument arguments said says say therefore whatever wherever another made make makes making first second third
one two three four five many must also supra ante post infra ibid id cert certiorari petition petitioner petitioners respondent
respondents appellant appellee brief app part parts footnote note notes page pages respect fact facts point points result
rule rules law laws legal stat code ct ed rev cir dist supp reporter well indeed simply merely clearly instead believe think
think thought therefore although amici amicus curiae granted denied affirm affirmed reverse reversed remand remanded vacate
vacated state states united government federal mr mrs chief join joins joined whom""".split())
WORD = re.compile(r"[a-z][a-z\-']{3,}")


def tokens(t):
    t = re.sub(r"\d+\s+(?:U\.\s?S\.|S\.\s?Ct\.|L\.\s?Ed\.?\s?2?d?|F\.\s?\dd)\s+\d+", " ", t)  # drop citations
    w = [x.strip("-'") for x in WORD.findall(t.lower())]
    w = [x for x in w if len(x) > 3 and x not in STOP]
    return w + [a + " " + b for a, b in zip(w, w[1:])]


docs = [Counter(tokens(t)) for t in D["text"]]
df = Counter()
for c in docs:
    df.update(c.keys())
N = len(docs)
idf = {k: math.log(N / v) for k, v in df.items() if v >= 3 and v <= N * 0.4}


def excerpt(t):
    t = re.sub(r"\s+", " ", t)
    m = re.search(r"dissenting(?: in part)?\.\s*", t[:700])
    t = t[m.end():] if m else t
    t = re.sub(r"^\*?\d+\s*", "", t)
    s = t[:240]
    cut = s.rfind(". ")
    return (s[:cut + 1] if cut > 120 else s.rstrip() + "…")


recs = []
for (r, c) in zip(D.itertuples(), docs):
    total = sum(c.values()) or 1
    scored = sorted(((v / total * idf[k], k) for k, v in c.items() if k in idf), reverse=True)[:16]
    top = max((s for s, _ in scored), default=1) or 1
    recs.append({
        "k": r.opinion_key, "c": r.case_name, "y": int(r.year) if pd.notna(r.year) else None,
        "a": str(r.author).title() if isinstance(r.author, str) else "",
        "v": int(r.vindicated), "g": int(r.years_to_vindication) if pd.notna(r.years_to_vindication) else None,
        "f": int(r.first_cited_year) if pd.notna(r.first_cited_year) else None, "n": int(r.n_majority_cites),
        "t": {k: round(s / top, 1) for s, k in scored},
        "x": excerpt(r.text),
    })
recs = [r for r in recs if r["y"] and r["t"]]
vocab = sorted({k for r in recs for k in r["t"]})
out = {"idf": {k: round(idf[k], 2) for k in vocab}, "docs": recs}
json.dump(out, open("data/search_index.json", "w"), separators=(",", ":"), ensure_ascii=False)
print(f"{len(recs):,} dissents indexed, vocab {len(vocab):,}")
# sanity: search double jeopardy
q = ["double jeopardy", "jeopardy", "separate sovereigns", "sovereigns", "prosecution", "successive"]
sc = sorted(((sum(r["t"].get(k, 0) * idf.get(k, 0) for k in q), r["c"], r["y"], r["a"], r["v"]) for r in recs), reverse=True)[:8]
for s in sc: print(round(s[0], 2), s[1:])
