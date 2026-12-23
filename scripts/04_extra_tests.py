"""Metadata baselines, the first planned code test (50 SVD components) and the pipeline check."""
import numpy as np
import pandas as pd
from sklearn.decomposition import TruncatedSVD
from sklearn.feature_extraction.text import TfidfTransformer
from sklearn.linear_model import LogisticRegression
from sklearn.pipeline import make_pipeline
from sklearn.preprocessing import StandardScaler

from common import (CODE, EFFORT, METRICS, NUMERIC, RESULTS, SIZE, booster, choose_vocabulary,
                    ci, cluster_boots, folds, load_agent_data, roc_auc_score)

df, cats, study = load_agent_data()
y, g, rows = study.y, df["repo_id"].values, np.arange(len(df))
sets = {"size": SIZE, "size+effort": EFFORT, "size+effort+history": NUMERIC, "all": NUMERIC + cats}
base = {(n, k): np.zeros(len(y)) for n in sets for k in ("logistic", "lightgbm")}
svd50 = np.zeros(len(y))
for seed in range(10):
    for train, test in folds(5, rows, y, g, seed):
        for (n, k), p in base.items():
            X = df[sets[n]].values
            m = booster() if k == "lightgbm" else make_pipeline(
                StandardScaler(), LogisticRegression(C=0.1, max_iter=2000))
            p[test] += m.fit(X[train], y[train]).predict_proba(X[test])[:, 1] / 10
        vocab = choose_vocabulary(study.counts[train])
        tfidf = TfidfTransformer(sublinear_tf=True).fit(study.counts[train][:, vocab])
        Z = tfidf.transform(study.counts[train][:, vocab])
        svd = TruncatedSVD(50, random_state=0).fit(Z)
        Zt = svd.transform(tfidf.transform(study.counts[test][:, vocab]))
        m = booster().fit(np.c_[study.M[train], svd.transform(Z)], y[train])
        svd50[test] += m.predict_proba(np.c_[study.M[test], Zt])[:, 1] / 10
    print(f"  repeat {seed + 1}/10", flush=True)

boots, out = cluster_boots(rows, g, y), []
for (n, k), p in base.items():
    out.append(["baseline " + n, k, "AUC", roc_auc_score(y, p),
                *ci([roc_auc_score(y[b], p[b]) for b in boots], 95)])
for metric, f in METRICS.items():
    out.append(["svd50", "value", metric, f(y, svd50), *ci([f(y[b], svd50[b]) for b in boots])])
    for ref, p in [("vs_meta", base["all", "lightgbm"]), ("vs_effort", base["size+effort", "lightgbm"])]:
        out.append(["svd50", ref, metric, f(y, svd50) - f(y, p),
                    *ci([f(y[b], svd50[b]) - f(y[b], p[b]) for b in boots])])

is_fix = (df["task"] == "fix").astype(int).values
boots_fix = cluster_boots(rows, g, is_fix)
for kind in CODE:
    p = np.zeros(len(y))
    for train, test in folds(5, rows, is_fix, g, 0):
        p[test] = study.code_logit(kind, train, test, is_fix)
    out.append(["fix_type", kind, "AUC", roc_auc_score(is_fix, p),
                *ci([roc_auc_score(is_fix[b], p[b]) for b in boots_fix])])
pd.DataFrame(out, columns=["analysis", "item", "metric", "value", "lo", "hi"]).to_csv(
    RESULTS / "extra_tests.csv", index=False)
print("done")
