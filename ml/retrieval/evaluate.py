"""
Retrieval evaluation: given a case, does a system find the precedents it relies on?

Setup
  corpus   every majority opinion 1955-2020 (one document per case, keyed by Harvard cap_id)
  queries  our 2016-2019 cases (the vote-prediction test terms), query text = the question
           the case decided (data/case_info.json), else the first 1,500 characters of the majority
  relevant the earlier Supreme Court cases its opinions actually cite (Harvard "cites_to"),
           i.e. silver labels; no hand-labeling needed
  date gate only documents decided BEFORE the query case can be returned

Systems (add your own with @system("name")):
  bm25     keyword baseline (Okapi BM25, k1=1.5, b=0.75)
  tfidf    cosine TF-IDF, the approach the current agent search uses
  dense    sentence-transformers embeddings (only if the package is installed)

Metrics: Precision@K, Recall@K, nDCG@K for K = 5, 10, 20 (binary relevance), averaged over queries.

    python -m ml.retrieval.evaluate [--max-queries 200]
Writes ml/outputs/retrieval_metrics.csv
"""
from __future__ import annotations

import argparse
import json
import math
import re

import numpy as np
import pandas as pd
from scipy import sparse
from sklearn.feature_extraction.text import CountVectorizer, TfidfVectorizer

from ml.config import DATA, OUT

KS = (5, 10, 20)
DOC_CHARS = 20000          # first part of each majority opinion; keeps memory and time reasonable
SYSTEMS = {}


def system(name):
    def reg(fn):
        SYSTEMS[name] = fn
        return fn
    return reg


# ------------------------------------------------------------------ data
CITE_STRIP = re.compile(r"\d+\s+(U\.\s?S\.|S\.\s?Ct\.|L\.\s?Ed\.(\s?2d)?)\s+\d+|\b\w+ v\. \w+")


def clean(t: str) -> str:
    """Drop citation strings and 'X v. Y' names so systems can't win by matching case names."""
    return CITE_STRIP.sub(" ", str(t))


def load():
    parts = [pd.read_csv(DATA / f, usecols=["case_id", "cap_id", "case_name", "decision_date", "kind", "text"])
             for f in ("opinions_split.csv", "opinions_older_split.csv") if (DATA / f).exists()]
    ops = pd.concat(parts, ignore_index=True)
    maj = ops[(ops["kind"] == "majority") & ops["text"].notna()].copy()
    maj["date"] = pd.to_datetime(maj["decision_date"], errors="coerce")
    maj = maj.dropna(subset=["date"])
    maj["n"] = [len(t) for t in maj["text"]]
    docs = maj.sort_values("n", ascending=False).drop_duplicates("cap_id").copy()
    del ops, maj
    docs["cap_id"] = docs["cap_id"].astype(int)
    docs["first"] = [str(t)[:1500] for t in docs["text"]]                  # query fallback
    docs["doc"] = [clean(str(t)[:DOC_CHARS]) for t in docs["text"]]
    docs = docs.drop(columns="text").reset_index(drop=True)

    cit = pd.concat([pd.read_csv(DATA / f) for f in ("citations_all.csv",) if (DATA / f).exists()])
    info = json.loads((DATA / "case_info.json").read_text(encoding="utf-8")) if (DATA / "case_info.json").exists() else {}
    cases = pd.read_csv(DATA / "cases_clean.csv")
    test_ids = set(cases.loc[cases["year"].between(2016, 2019), "case_id"])

    in_corpus = set(docs["cap_id"])
    queries = []
    for cid, g in cit[cit["case_id"].isin(test_ids)].groupby("case_id"):
        own = docs[docs["case_id"] == cid]
        if own.empty:
            continue
        qdate, qcap = own["date"].iloc[0], int(own["cap_id"].iloc[0])
        rel = {int(x) for s in g["cited_cap_ids"].dropna().astype(str) for x in s.split(";") if x.strip().isdigit()}
        rel = {r for r in rel if r in in_corpus and r != qcap}
        rel = {r for r in rel if docs.loc[docs["cap_id"] == r, "date"].iloc[0] < qdate}
        if not rel:
            continue
        text = (info.get(cid) or {}).get("q") or own["first"].iloc[0]
        queries.append({"case_id": cid, "cap_id": qcap, "date": qdate, "text": clean(text), "relevant": rel})
    return docs, queries


# ------------------------------------------------------------------ systems
@system("bm25")
def bm25(docs: pd.DataFrame):
    cv = CountVectorizer(stop_words="english", min_df=2, max_df=0.5, ngram_range=(1, 2), max_features=300_000)
    tf = cv.fit_transform(docs["doc"]).tocsc().astype(np.float32)
    n, dl = tf.shape[0], np.asarray(tf.sum(axis=1)).ravel()
    df = np.diff(tf.indptr)
    idf = np.log1p((n - df + 0.5) / (df + 0.5)).astype(np.float32)
    k1, b = 1.5, 0.75
    tf = tf.tocoo()
    denom = tf.data + k1 * (1 - b + b * dl[tf.row] / dl.mean())
    w = sparse.csr_matrix((tf.data * (k1 + 1) / denom * idf[tf.col], (tf.row, tf.col)), shape=tf.shape)

    def score(q: str) -> np.ndarray:
        qv = (cv.transform([q]) > 0).astype(np.float32)
        return np.asarray(w @ qv.T.toarray()).ravel()
    return score


@system("tfidf")
def tfidf(docs: pd.DataFrame):
    v = TfidfVectorizer(stop_words="english", min_df=2, max_df=0.5, sublinear_tf=True, max_features=300_000)
    m = v.fit_transform(docs["doc"])

    def score(q: str) -> np.ndarray:
        return (m @ v.transform([q]).T).toarray().ravel()
    return score


@system("dense")
def dense(docs: pd.DataFrame):
    from sentence_transformers import SentenceTransformer     # optional dependency
    model = SentenceTransformer("all-MiniLM-L6-v2")
    cache = OUT / "dense_doc_emb.npy"
    if cache.exists() and np.load(cache).shape[0] == len(docs):
        emb = np.load(cache)
    else:
        emb = model.encode(docs["doc"].str[:2000].tolist(), batch_size=64, normalize_embeddings=True,
                           show_progress_bar=True)
        np.save(cache, emb)

    def score(q: str) -> np.ndarray:
        return emb @ model.encode([q], normalize_embeddings=True)[0]
    return score


# ------------------------------------------------------------------ metrics
def at_k(ranked: list[int], relevant: set[int], k: int) -> tuple[float, float, float]:
    top = ranked[:k]
    hits = [1.0 if d in relevant else 0.0 for d in top]
    p = sum(hits) / k
    r = sum(hits) / len(relevant)
    dcg = sum(h / math.log2(i + 2) for i, h in enumerate(hits))
    idcg = sum(1 / math.log2(i + 2) for i in range(min(k, len(relevant))))
    return p, r, dcg / idcg if idcg else 0.0


def evaluate(name, make, docs, queries) -> dict:
    score = make(docs)
    dates, caps = docs["date"].values, docs["cap_id"].values
    acc = {f"{m}@{k}": [] for k in KS for m in ("P", "R", "nDCG")}
    for q in queries:
        s = score(q["text"]).astype(float)
        s[dates >= np.datetime64(q["date"])] = -np.inf          # date gate: nothing from the future
        top = np.argsort(-s)[:max(KS)]
        ranked = [int(caps[i]) for i in top if np.isfinite(s[i])]
        for k in KS:
            p, r, n = at_k(ranked, q["relevant"], k)
            acc[f"P@{k}"].append(p), acc[f"R@{k}"].append(r), acc[f"nDCG@{k}"].append(n)
    return {"system": name, "n_queries": len(queries), **{k: float(np.mean(v)) for k, v in acc.items()}}


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--max-queries", type=int)
    ap.add_argument("--systems", nargs="*", default=list(SYSTEMS))
    a = ap.parse_args()
    docs, queries = load()
    if a.max_queries:
        queries = queries[:a.max_queries]
    print(f"corpus: {len(docs):,} majority opinions | queries: {len(queries)} cases (2016-2019) | "
          f"avg relevant per query: {np.mean([len(q['relevant']) for q in queries]):.1f}")
    rows = []
    for name in a.systems:
        try:
            rows.append(evaluate(name, SYSTEMS[name], docs, queries))
            print(f"  done: {name}")
        except ImportError as e:
            print(f"  skipped {name}: {e}")
    res = pd.DataFrame(rows)
    OUT.mkdir(parents=True, exist_ok=True)
    res.to_csv(OUT / "retrieval_metrics.csv", index=False)
    print("\n" + res.round(3).to_string(index=False))


if __name__ == "__main__":
    main()
