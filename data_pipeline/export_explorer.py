"""Export data/explorer_data.json for the Dissent Explorer page."""
import pandas as pd, json
L = pd.read_csv("data/dissent_labels.csv")
H = pd.read_csv("data/vindication_hits.csv")
L["author"] = L["author"].fillna("").astype(str).str.title()
H = H[H.dissent_key.notna() & (H.years_later >= 2)].copy()
v = L[L.vindicated == 1]
recs = []
for r in v.itertuples():
    hs = H[H.dissent_key == r.opinion_key].sort_values("citing_year").drop_duplicates("citing_case")
    recs.append({"id": r.opinion_key, "case": r.case_name, "year": int(r.year), "author": r.author,
                 "n": int(r.n_majority_cites), "first": int(r.first_cited_year), "gap": int(r.years_to_vindication),
                 "cites": [{"case": h.citing_name, "year": int(h.citing_year), "quote": str(h.quote)[:520]} for h in hs.head(6).itertuples()]})
nv = L[(L.vindicated == 0) & (L.year <= 1995) & (L.n_chars > 8000) & (L.author != "")].sample(150, random_state=1)
dec = L.assign(dec=(L.year // 10 * 10)).groupby("dec").agg(total=("vindicated", "size"), vind=("vindicated", "sum")).reset_index()
jus = L[L.author != ""].groupby("author").agg(dissents=("vindicated", "size"), vind=("vindicated", "sum")).reset_index()
jus = jus[jus.dissents >= 25].sort_values("vind", ascending=False)
out = {"per_year": {int(k): int(c) for k, c in L.year.dropna().astype(int).value_counts().sort_index().items()}, "total": int(len(L)), "vindicated": int(L.vindicated.sum()), "median_gap": float(v.years_to_vindication.median()),
       "decades": dec.to_dict("records"), "justices": jus.to_dict("records"),
       "vind": recs, "pool": [{"case": r.case_name, "year": int(r.year), "author": r.author} for r in nv.itertuples()]}
json.dump(out, open("data/explorer_data.json", "w"), default=int, separators=(",", ":"))
print(len(recs), "vindicated exported")
