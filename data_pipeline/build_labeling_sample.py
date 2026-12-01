"""
Build the shared labeling sample: 100 passages where a later majority opinion
refers to an earlier dissent. Everyone labels the SAME rows independently.

    60 from citation-format matches  (step 3:  "(Stevens, J., dissenting)")
    40 from prose mentions           (step 3b: "In his dissenting opinion in Bowers...")
Spread across decades; known adoptions are always included so every label gets examples.

Writes labeling/labeling_sample_v1.csv
"""
import pandas as pd

SEED = 541
H = pd.read_csv("data/vindication_hits.csv")
P = pd.read_csv("data/prose_mentions.csv")
L = pd.read_csv("data/dissent_labels.csv").set_index("opinion_key")

cit = H[H["dissent_key"].notna() & (H["years_later"] >= 2)].copy()
cit["source"] = "citation"
cit["cited_name"] = cit["dissent_key"].map(L["case_name"])
cit["cited_year"] = cit["dissent_key"].map(L["year"])
cit["passage"] = cit["context"]
cit = cit.drop_duplicates(["citing_case", "dissent_key"])

pro = P[~P["also_in_citation_matches"]].copy()
pro["source"] = "prose"
pro["cited_year"] = pro["citing_year"] - pro["years_later"]

cols = ["source", "dissent_key", "cited_name", "cited_year", "dissent_author", "citing_case", "citing_name", "citing_year", "years_later", "passage"]
cit, pro = cit[cols], pro[cols]

# known adoptions we always include (they anchor the "adopted" label)
MUST = [("Grady v. Corbin", "United States v. Dixon"), ("Stanford v. Kentucky", "Roper v. Simmons"),
        ("Bowers v. Hardwick", "Lawrence v. Texas"), ("Metro Broadcasting", "Adarand"),
        ("Poe v. Ullman", "Planned Parenthood"), ("Stone v. Powell", "United States v. Leon")]
both = pd.concat([cit, pro])
must = pd.concat([both[both["cited_name"].str.startswith(a, na=False) & both["citing_name"].str.startswith(b, na=False)].head(1) for a, b in MUST])


def spread(df, n, seed):
    """sample n rows spread evenly across the decade of the citing opinion"""
    df = df.assign(decade=(df["citing_year"] // 10) * 10)
    per = max(1, n // df["decade"].nunique())
    s = df.groupby("decade", group_keys=False).apply(lambda g: g.sample(min(len(g), per), random_state=seed))
    if len(s) < n:
        s = pd.concat([s, df.drop(s.index).sample(n - len(s), random_state=seed)])
    return s.drop(columns="decade").head(n)


rest_cit = cit.drop(index=must.index, errors="ignore")
rest_pro = pro.drop(index=must.index, errors="ignore")
n_cit = 60 - (must["source"] == "citation").sum()
n_pro = 40 - (must["source"] == "prose").sum()
sample = pd.concat([must, spread(rest_cit, n_cit, SEED), spread(rest_pro, n_pro, SEED)])
sample = sample.drop_duplicates(["citing_case", "dissent_key"]).sample(frac=1, random_state=SEED).reset_index(drop=True)
sample.insert(0, "id", [f"S{i + 1:03d}" for i in range(len(sample))])
sample["label"] = ""
sample["confidence"] = ""
sample["notes"] = ""
sample.to_csv("labeling/labeling_sample_v1.csv", index=False)

print(f"rows: {len(sample)} | by source: {sample['source'].value_counts().to_dict()}")
print("known adoptions included:", must[["cited_name", "citing_name"]].values.tolist())
print("citing decades:", (sample["citing_year"] // 10 * 10).value_counts().sort_index().to_dict())
