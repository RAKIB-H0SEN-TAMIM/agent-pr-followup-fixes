"""Exploratory follow-up to the within-repository check. Rules: ADDED_CHECKS_PLAN.md, 1a to 1e."""
import numpy as np
import pandas as pd
from scipy.stats import rankdata

from common import RESULTS, ci, cluster_boots, load_agent_data

df, _, _ = load_agent_data()
g = df["repo_id"].values
SIMPLE = {"lines changed": (np.expm1(df.n_added) + np.expm1(df.n_deleted)).values,
          "files changed": df.n_files.values, "commits": df.n_commits.values,
          "not a documentation PR": (df.task != "docs").values.astype(float)}


def auc(y, p):
    r, n = rankdata(p), y.sum()
    return (r[y == 1].sum() - n * (n + 1) / 2) / (n * (len(y) - n))


out = []
for variant in ("released", "drop35", "docs_to_negative", "drop_chronicle_wire"):
    P = pd.read_csv(RESULTS / variant / "predictions_unseen.csv")
    y, ok = P["y"].values, P["meta"].notna().values
    S = {"all metadata": P["meta"].values, "size + effort": P["effort"].values,
         "UniXcoder only": P["unixcoder_only"].values, "TF-IDF only": P["tfidf_only"].values,
         "metadata + UniXcoder": P["meta+unixcoder"].values, **SIMPLE}
    groups = [np.where(ok & (g == r))[0] for r in np.unique(g[ok])]
    groups = [i for i in groups if 0 < y[i].sum() < len(i)]
    for k in ("UniXcoder", "TF-IDF"):
        c = np.full(len(y), np.nan)
        for i in groups:
            c[i] = rankdata(S["size + effort"][i]) / len(i) + rankdata(S[f"{k} only"][i]) / len(i)
        S[f"rank average of size + effort and {k}"] = c
        c = np.full(len(y), np.nan)
        for i in groups:
            c[i] = rankdata(S["lines changed"][i]) / len(i) + rankdata(S[f"{k} only"][i]) / len(i)
        S[f"rank average of lines changed and {k}"] = c
    within = sum(y[i].sum() * (len(i) - y[i].sum()) for i in groups)
    out.append([variant, 2, len(groups), int(y[ok].sum()), "share of all pairs that lie inside a repository",
                within / (y[ok].sum() * (ok.sum() - y[ok].sum())), np.nan, np.nan])
    out.append([variant, 2, len(groups), int(y[ok].sum()), "pooled ROC-AUC of lines changed",
                auc(y[ok], S["lines changed"][ok]), np.nan, np.nan])
    for smallest in (2, 10, 20):
        G = [i for i in groups if len(i) >= smallest]
        A = {m: np.array([auc(y[i], p[i]) for i in G]) for m, p in S.items()}
        draw = np.random.default_rng(0).integers(0, len(G), (1000, len(G)))
        add = lambda name, a: out.append([variant, smallest, len(G), int(sum(y[i].sum() for i in G)),
                                          name, a.mean(), *ci(a[draw].mean(1))])
        for m in A:
            add(m, A[m])
        for a, b in [("UniXcoder only", "all metadata"), ("UniXcoder only", "size + effort"),
                     ("TF-IDF only", "all metadata"), ("TF-IDF only", "size + effort"),
                     ("size + effort", "all metadata"), ("lines changed", "all metadata"),
                     ("lines changed", "size + effort"), ("UniXcoder only", "lines changed"),
                     ("TF-IDF only", "lines changed"),
                     ("rank average of lines changed and UniXcoder", "lines changed"),
                     ("rank average of lines changed and TF-IDF", "lines changed"),
                     ("rank average of size + effort and UniXcoder", "size + effort"),
                     ("rank average of size + effort and TF-IDF", "size + effort")]:
            add(f"{a} minus {b}", A[a] - A[b])
        if smallest == 2:
            rng = np.random.default_rng(1)
            Y = [np.array([rng.permutation(y[i]) for _ in range(2000)]) for i in G]
            for m in ("all metadata", "size + effort", "UniXcoder only", "TF-IDF only", "lines changed"):
                null = np.zeros(2000)
                for i, yy in zip(G, Y):
                    r, n = rankdata(S[m][i]), y[i].sum()
                    null += ((yy * r).sum(1) - n * (n + 1) / 2) / (n * (len(i) - n)) / len(G)
                p = (1 + (null >= A[m].mean() - 1e-12).sum()) / 2001
                out.append([variant, 2, len(G), np.nan, f"permutation p, {m}", p, *ci(null)])
t = pd.DataFrame(out, columns=["labels", "min_prs", "repositories", "positives", "item", "value", "lo", "hi"])
t.to_csv(RESULTS / "added_checks" / "within_repository_followup.csv", index=False)
y, p = df["y"].values, SIMPLE["lines changed"]           # pooled interval of the line count
b = [auc(y[i], p[i]) for i in cluster_boots(np.arange(len(y)), g, y)]
pd.DataFrame([["released", "pooled ROC-AUC of lines changed", auc(y, p), *ci(b)]],
             columns=["labels", "item", "value", "lo", "hi"]).to_csv(RESULTS / "added_checks" / "line_count_pooled.csv", index=False)
print("done")
