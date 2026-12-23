"""Post hoc checks on the saved predictions (no training). Rules: ADDED_CHECKS_PLAN.md, items 1 to 4."""
import numpy as np
import pandas as pd

from common import RESULTS, ci, cluster_boots, load_agent_data, roc_auc_score, verdict_paper

df, _, _ = load_agent_data()
g = df["repo_id"].values
lines = (np.expm1(df.n_added) + np.expm1(df.n_deleted)).values
MODELS = ["meta", "effort", "unixcoder_only", "tfidf_only", "meta+unixcoder", "meta+tfidf",
          "fusion+unixcoder", "fusion+tfidf"]


def weighted_auc(y, p, w):
    """ROC-AUC with observation weights; ties count one half."""
    return roc_auc_score(y, p, sample_weight=w)


def within(y, p, rows):
    """ROC-AUC, pairs and number of positives for every repository with both outcomes."""
    out = {}
    for r in np.unique(g[rows]):
        i = rows[g[rows] == r]
        if 0 < y[i].sum() < len(i):
            out[r] = (roc_auc_score(y[i], p[i]), y[i].sum() * (len(i) - y[i].sum()), y[i].sum())
    return out


def recall_prs(y, p, share=0.2):
    k = int(round(share * len(p)))
    return y[np.argsort(-p, kind="stable")[:k]].sum() / y.sum()


def recall_lines(y, p, n, share=0.2):
    o = np.argsort(-p, kind="stable")
    return y[o][np.cumsum(n[o]) <= share * n.sum()].sum() / y.sum()


wr, ep, tri, infl = [], [], [], []
tests = [("released", t) for t in ("unseen", "fix_group", "random")] + [
    (v, "unseen") for v in ("drop35", "docs_to_negative", "drop_chronicle_wire")]
for variant, test in tests:
    P = pd.read_csv(RESULTS / variant / f"predictions_{test}.csv")
    assert (P["id"].values == df["id"].values).all()
    y, rows = P["y"].values, np.where(P["meta"].notna())[0]
    boots = cluster_boots(rows, g, y)
    # 1. inside repositories: resample the repositories that have both outcomes
    W = {m: within(y, P[m].values, rows) for m in MODELS}
    repos = list(W["meta"])
    A = {m: np.array([W[m][r][0] for r in repos]) for m in MODELS}
    pairs = np.array([W["meta"][r][1] for r in repos], float)
    draw = np.random.default_rng(0).integers(0, len(repos), (1000, len(repos)))
    for m in MODELS:
        b = A[m][draw]
        wr.append([variant, test, m, "score", len(repos), A[m].mean(), *ci(b.mean(1)),
                   np.average(A[m], weights=pairs),
                   *ci((b * pairs[draw]).sum(1) / pairs[draw].sum(1)), ""])
    for m in MODELS[4:]:
        row = []
        for ref in ("meta", "effort"):
            d = A[m] - A[ref]
            b = d[draw]
            row.append([d.mean(), *ci(b.mean(1)), np.average(d, weights=pairs),
                        *ci((b * pairs[draw]).sum(1) / pairs[draw].sum(1))])
        v = verdict_paper(row[0][1], row[0][2], row[1][1])
        wr.append([variant, test, m, "vs_meta", len(repos), *row[0], v])
        wr.append([variant, test, m, "vs_effort", len(repos), *row[1], ""])
    # 2. every fix episode counts once
    size = pd.Series(y[rows]).groupby(df["fix_group"].values[rows]).transform("sum").values
    w = np.ones(len(y))
    w[rows] = np.where(y[rows] == 1, 1 / np.maximum(size, 1), 1)
    val = {m: weighted_auc(y[rows], P[m].values[rows], w[rows]) for m in MODELS}
    bs = {m: np.array([weighted_auc(y[b], P[m].values[b], w[b]) for b in boots]) for m in MODELS}
    n_ep = w[rows][y[rows] == 1].sum()
    for m in MODELS:
        ep.append([variant, test, m, "score", n_ep, val[m], *ci(bs[m]), ""])
    for m in MODELS[4:]:
        a, b = ci(bs[m] - bs["meta"]), ci(bs[m] - bs["effort"])
        ep.append([variant, test, m, "vs_meta", n_ep, val[m] - val["meta"], *a, verdict_paper(*a, b[0])])
        ep.append([variant, test, m, "vs_effort", n_ep, val[m] - val["effort"], *b, ""])
    # 3. influence of single repositories
    if test == "unseen":
        for m in ("meta+unixcoder", "meta+tfidf"):
            f = lambda i: roc_auc_score(y[i], P[m].values[i]) - roc_auc_score(y[i], P["meta"].values[i])
            full = f(rows)
            for r in np.unique(g[rows][y[rows] == 1]):
                i = rows[g[rows] != r]
                infl.append([variant, m, r, int((g[rows] == r).sum()), int(y[rows][g[rows] == r].sum()),
                             full, f(i), f(i) - full])
    # 4. triage
    Q = {m: P[m].values for m in MODELS} | {"lines_changed": lines}
    for name, f in [("recall_top20_prs", lambda i, p: recall_prs(y[i], p[i])),
                    ("recall_20pct_lines", lambda i, p: recall_lines(y[i], p[i], lines[i]))]:
        v = {m: f(rows, p) for m, p in Q.items()}
        b = {m: np.array([f(i, p) for i in boots]) for m, p in Q.items()}
        for m in Q:
            tri.append([variant, test, name, m, "score", v[m], *ci(b[m])])
        for m in list(MODELS[4:]) + ["effort", "lines_changed"]:
            tri.append([variant, test, name, m, "vs_meta", v[m] - v["meta"], *ci(b[m] - b["meta"])])
out = RESULTS / "added_checks"
out.mkdir(exist_ok=True)
pd.DataFrame(wr, columns=["labels", "test", "model", "row", "repositories", "mean", "lo", "hi",
                          "pooled_pairs", "pooled_lo", "pooled_hi", "verdict"]).to_csv(out / "within_repository.csv", index=False)
pd.DataFrame(ep, columns=["labels", "test", "model", "row", "episodes", "value", "lo", "hi", "verdict"]).to_csv(
    out / "episode_weighted.csv", index=False)
pd.DataFrame(infl, columns=["labels", "model", "repo_id", "prs", "positives", "gain_all", "gain_without",
                            "change"]).to_csv(out / "influence.csv", index=False)
pd.DataFrame(tri, columns=["labels", "test", "metric", "model", "row", "value", "lo", "hi"]).to_csv(
    out / "triage.csv", index=False)
print("done")
