"""
Time-machine backtest: using only what was known at a cutoff year, can we predict which
dissents a later majority will cite in the next 10 years?

    python -m experiments.time_machine.backtest

For a cutoff year T, every dissent written before T is a row. Its features use only
information available before T: the dissent's own text and metadata (known when it was
written) and majority citations made before T. The answer is whether a majority cites it
in [T, T + WINDOW). This uses the formal "(Name, J., dissenting)" citations from step 3
(at least 2 years after the dissent), because they are exact. Plain-text mentions and
Tool D's AI labels are not used here.

Training is honest: to test cutoff T, models learn only from earlier cutoffs whose whole
10-year window had ended by T, so no answer they learn from comes from on or after T.

Writes experiments/time_machine/results/ (scores, ranks of known examples, curve data).
"""
from __future__ import annotations

import json
from pathlib import Path

import numpy as np
import pandas as pd
from scipy.sparse import csr_matrix, hstack
from sklearn.feature_extraction.text import TfidfVectorizer
from sklearn.linear_model import LogisticRegression
from sklearn.metrics import average_precision_score, roc_auc_score
from sklearn.preprocessing import StandardScaler

from ml.config import DATA

HERE = Path(__file__).resolve().parent
OUT = HERE / "results"
WINDOW = 10                       # years after the cutoff that count as "cited later"
CUTOFFS = list(range(1970, 2006, 5))
TEST_CUTOFFS = [1990, 1995, 2000, 2005]
MIN_GAP = 2                       # the pipeline's rule: a citation must come 2+ years after the dissent
NUMERIC = ["age", "log_len", "concur_and_dissent", "n_dissents_in_case",
           "cites_before", "cited_before", "years_since_last_cite",
           "justice_rate_before", "justice_n_before"]


def load() -> tuple[pd.DataFrame, pd.DataFrame]:
    """Dissents (with text) and the majority citations of them."""
    lab = pd.read_csv(DATA / "dissent_labels.csv")
    text = pd.read_csv(DATA / "dissents.csv.gz", usecols=["opinion_key", "text"])
    d = lab.merge(text, on="opinion_key", how="left")
    d["text"] = d["text"].fillna("")
    d["author"] = d["author"].fillna("").str.title()
    d["n_dissents_in_case"] = d.groupby("case_id")["opinion_key"].transform("count")
    hits = pd.read_csv(DATA / "vindication_hits.csv")
    hits = hits[hits["dissent_key"].notna() & (hits["years_later"] >= MIN_GAP)]
    hits = hits.drop_duplicates(["citing_case", "dissent_key"])[["dissent_key", "citing_case", "citing_year"]]
    return d.reset_index(drop=True), hits


def rows_at(t: int, d: pd.DataFrame, hits: pd.DataFrame) -> pd.DataFrame:
    """One row per dissent written before t. Features use only citations before t."""
    pool = d[d["year"] < t].copy()
    past = hits[hits["citing_year"] < t]
    future = hits[(hits["citing_year"] >= t) & (hits["citing_year"] < t + WINDOW)]
    n = past.groupby("dissent_key")["citing_case"].nunique()
    last = past.groupby("dissent_key")["citing_year"].max()
    pool["cutoff"] = t
    pool["age"] = t - pool["year"]
    pool["log_len"] = np.log1p(pool["n_chars"].fillna(0))
    pool["concur_and_dissent"] = (pool["kind"] == "concur_and_dissent").astype(int)
    pool["cites_before"] = pool["opinion_key"].map(n).fillna(0)
    pool["cited_before"] = (pool["cites_before"] > 0).astype(int)
    pool["years_since_last_cite"] = (t - pool["opinion_key"].map(last)).fillna(pool["age"] + 10)
    # how often this justice's earlier dissents had been cited, as of t (smoothed)
    by_j = pool.groupby("author").agg(j_n=("opinion_key", "size"), j_cited=("cited_before", "sum"))
    prior = pool["cited_before"].mean()
    rate = (by_j["j_cited"] + 5 * prior) / (by_j["j_n"] + 5)
    pool["justice_rate_before"] = pool["author"].map(rate)
    pool["justice_n_before"] = np.log1p(pool["author"].map(by_j["j_n"]))
    pool["y"] = pool["opinion_key"].isin(set(future["dissent_key"])).astype(int)
    pool["latest_date_used"] = int(past["citing_year"].max()) if len(past) else None
    return pool


def precision_at(y, s, k):
    k = min(k, len(y))
    return float(np.asarray(y)[np.argsort(-np.asarray(s), kind="stable")[:k]].mean())


def score(y, s) -> dict:
    return {"pr_auc": average_precision_score(y, s), "roc_auc": roc_auc_score(y, s),
            "p_at_50": precision_at(y, s, 50), "p_at_100": precision_at(y, s, 100)}


def models(train: pd.DataFrame, test: pd.DataFrame) -> dict[str, np.ndarray]:
    """Scores for the test rows. Higher = more likely to be cited in the next 10 years."""
    out = {"random (base rate)": np.random.default_rng(541).random(len(test)),
           "cited before (count)": test["cites_before"].to_numpy() + 1e-6 * -test["age"].to_numpy(),
           "newest first": -test["age"].to_numpy().astype(float)}
    sc = StandardScaler().fit(train[NUMERIC])
    xn_tr, xn_te = sc.transform(train[NUMERIC]), sc.transform(test[NUMERIC])
    lr = LogisticRegression(class_weight="balanced", max_iter=2000, C=0.5).fit(xn_tr, train["y"])
    out["logistic: history features"] = lr.predict_proba(xn_te)[:, 1]
    # the dissent's own words; vocabulary and weights come from training dissents only
    docs = train.drop_duplicates("opinion_key")
    tf = TfidfVectorizer(min_df=5, max_df=0.5, max_features=30000, sublinear_tf=True,
                         stop_words="english", ngram_range=(1, 2)).fit(docs["text"])
    x_tr = hstack([csr_matrix(xn_tr), tf.transform(train["text"])]).tocsr()
    x_te = hstack([csr_matrix(xn_te), tf.transform(test["text"])]).tocsr()
    lr2 = LogisticRegression(class_weight="balanced", max_iter=3000, C=0.5).fit(x_tr, train["y"])
    out["logistic: history + text"] = lr2.predict_proba(x_te)[:, 1]
    return out


def main() -> None:
    d, hits = load()
    rows = {t: rows_at(t, d, hits) for t in CUTOFFS}
    OUT.mkdir(parents=True, exist_ok=True)
    results, ranks, preds = [], [], []
    for t in TEST_CUTOFFS:
        train_cuts = [c for c in CUTOFFS if c + WINDOW <= t]
        train = pd.concat([rows[c] for c in train_cuts], ignore_index=True)
        test = rows[t].reset_index(drop=True)
        assert train["cutoff"].max() + WINDOW <= t, "training answers must end before the test cutoff"
        scored = models(train, test)
        preds.append(test[["opinion_key", "cutoff", "y"]].assign(**{k: v for k, v in scored.items()}))
        for name, s in scored.items():
            results.append({"cutoff": t, "model": name, "n": len(test), "positives": int(test["y"].sum()),
                            "base_rate": test["y"].mean(), "train_cutoffs": f"{min(train_cuts)}-{max(train_cuts)}",
                            **score(test["y"], s)})
            if name == "logistic: history + text":
                r = pd.Series(s).rank(ascending=False, method="min").astype(int)
                for key in ("cap_6216766#1", "cap_605301#2", "cap_6204722#4"):   # Booth/White, Gathers/O'Connor, Bowers/Stevens
                    hit = test.index[test["opinion_key"] == key]
                    if len(hit):
                        i = hit[0]
                        ranks.append({"cutoff": t, "dissent": f"{test.at[i, 'case_name']} ({test.at[i, 'year']}), "
                                      f"{test.at[i, 'author']}", "rank": int(r[i]), "of": len(test),
                                      "cited_in_window": int(test.at[i, "y"])})
    res = pd.DataFrame(results)
    pr = pd.concat(preds, ignore_index=True)
    pr.to_csv(OUT / "predictions.csv.gz", index=False)
    # 95% bootstrap intervals (resampling dissents within each test cutoff, 1,000 times)
    rng, boot = np.random.default_rng(541), []
    names = [c for c in pr.columns if c not in ("opinion_key", "cutoff", "y")]
    for t, g in pr.groupby("cutoff"):
        y = g["y"].to_numpy()
        for _ in range(1000):
            i = rng.integers(0, len(g), len(g))
            if y[i].sum() == 0:
                continue
            boot.append({"cutoff": t, **{n: average_precision_score(y[i], g[n].to_numpy()[i]) for n in names}})
    boot = pd.DataFrame(boot)
    best, rule = "logistic: history + text", "cited before (count)"
    ci = pd.DataFrame([{"model": n, "pr_auc_mean": boot.groupby("cutoff")[n].mean().mean(),
                        "lo": boot.groupby("cutoff")[n].quantile(0.025).mean(), "hi": boot.groupby("cutoff")[n].quantile(0.975).mean()}
                       for n in names] + [{"model": f"{best} minus {rule}",
                       "pr_auc_mean": (boot[best] - boot[rule]).mean(),
                       "lo": (boot[best] - boot[rule]).quantile(0.025), "hi": (boot[best] - boot[rule]).quantile(0.975),
                       "share_better": float(((boot[best] - boot[rule]) > 0).mean())}])
    ci.to_csv(OUT / "bootstrap_pr_auc.csv", index=False)
    res.to_csv(OUT / "backtest_scores.csv", index=False)
    pd.DataFrame(ranks).to_csv(OUT / "known_examples.csv", index=False)
    # when do dissents get cited? share cited by a majority within k years, by decade written
    first = hits.groupby("dissent_key")["citing_year"].min()
    curve = []
    for dec in (1960, 1970, 1980, 1990):
        grp = d[(d["year"] >= dec) & (d["year"] < dec + 10)]
        gap = first.reindex(grp["opinion_key"]).to_numpy() - grp["year"].to_numpy()
        for k in range(0, 31):
            ok = grp["year"].to_numpy() + k <= 2020          # only dissents we can follow for k years
            curve.append({"decade": dec, "years_after": k, "n": int(ok.sum()),
                          "share_cited": float(np.nanmean(np.where(ok, np.nan_to_num(gap, nan=1e9) <= k, np.nan)))})
    pd.DataFrame(curve).to_csv(OUT / "time_to_first_cite.csv", index=False)
    (OUT / "settings.json").write_text(json.dumps({"window": WINDOW, "cutoffs": CUTOFFS, "test_cutoffs": TEST_CUTOFFS,
                                                   "min_gap": MIN_GAP, "features": NUMERIC + ["tf-idf of dissent text"]}, indent=1))
    pd.set_option("display.width", 200)
    print(res.pivot_table(index="model", columns="cutoff", values="pr_auc").round(3).to_string())
    print("\nbase rates:", res.groupby("cutoff")["base_rate"].first().round(3).to_dict())
    print("\nmean over test cutoffs:")
    print(res.groupby("model")[["pr_auc", "roc_auc", "p_at_50", "p_at_100"]].mean().round(3).sort_values("pr_auc", ascending=False).to_string())
    print("\n95% bootstrap intervals (PR-AUC):")
    print(ci.round(3).to_string(index=False))
    print("\nknown examples (rank among all dissents at that cutoff):")
    print(pd.DataFrame(ranks).to_string(index=False))


if __name__ == "__main__":
    main()
