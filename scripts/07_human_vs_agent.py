"""RQ5: does the added value of code differ between agent and human PRs?

Needs human_frame.csv, human_term_counts.npz and human_unixcoder.npz (shipped, or made by
steps 05 and 06).
Usage: python 07_human_vs_agent.py [main | filter_check | filter_check_infold]
  filter_check         only agent PRs that pass the human PR filter; the TF-IDF vocabulary comes
                       from all PRs, as in the original run, so its TF-IDF rows are not in the paper
  filter_check_infold  the same check with the vocabulary chosen inside the training folds
"""
import sys

import numpy as np
import pandas as pd
from scipy import sparse

from common import CODE, DATA, RESULTS, Study, average_precision_score, ci, roc_auc_score

version = sys.argv[1] if len(sys.argv) > 1 else "main"
df = pd.read_csv(DATA / "human_frame.csv")
counts = sparse.load_npz(DATA / "human_term_counts.npz").tocsr()
emb = np.load(DATA / "human_unixcoder.npz")["emb"].astype(float)
assert len(df) == len(emb) == counts.shape[0]
if version.startswith("filter_check"):
    keep = ((df["cohort"] == "Human") | df["passes_filter"]).values
    df, emb, counts = df[keep].reset_index(drop=True), emb[keep], counts[keep]
out = RESULTS / f"human_{version}"
out.mkdir(parents=True, exist_ok=True)
numeric = ["n_added", "n_deleted", "n_files", "n_commits", "review_hours",
           "repo_prs_90d", "repo_fixes_90d", "file_prs_30d", "file_fixes_30d"]
M = np.c_[np.log1p(df[numeric].astype(float).fillna(0).clip(lower=0)),
          pd.get_dummies(df["task"], dtype=float)]
y, g, agent = df["y"].values, df["repo_id"].values, (df["cohort"] == "Agent").values
study = Study(M, None, counts, emb, y, fixed_vocabulary=version == "filter_check")
A, H = np.where(agent)[0], np.where(~agent)[0]
print(version, "| agent", len(A), y[A].sum(), "| human", len(H), y[H].sum(), flush=True)


def separate(groups):
    a, h = study.cross_validate(A, groups), study.cross_validate(H, groups)
    return {k: np.where(agent, a[k], h[k]) for k in a}


jobs = {"separate_unseen": lambda: separate(g),
        "pooled_unseen": lambda: study.cross_validate(np.arange(len(y)), g),
        "separate_random": lambda: separate(None)}
members = [np.where(g == r)[0] for r in np.unique(g)]
rng, boots = np.random.default_rng(0), []
for _ in range(1000):                           # repositories drawn jointly for both cohorts
    b = np.concatenate([members[i] for i in rng.integers(0, len(members), len(members))])
    if y[b][agent[b]].sum() and y[b][~agent[b]].sum():
        boots.append((b[agent[b]], b[~agent[b]]))

scores, gains, diffs = [], [], []
for name, job in jobs.items():
    path = out / f"predictions_{name}.csv"
    if not path.exists():
        print("running", name, flush=True)
        pd.DataFrame(job()).assign(pr_id=df["pr_id"], y=y, cohort=df["cohort"]).to_csv(
            path, index=False)
    P = pd.read_csv(path)
    keys = ["meta"] + [f"{k}_only" for k in CODE] + [f"meta+{k}" for k in CODE]
    pt, bt = {}, {}
    for i, (c, r) in enumerate([("Agent", A), ("Human", H)]):
        for k in keys:
            p = P[k].values
            pt[c, k] = roc_auc_score(y[r], p[r])
            bt[c, k] = np.array([roc_auc_score(y[b[i]], p[b[i]]) for b in boots])
            scores.append([name, c, k, pt[c, k], *ci(bt[c, k]), average_precision_score(y[r], p[r])])
    diffs.append([name, "metadata AUC", pt["Agent", "meta"] - pt["Human", "meta"],
                  *ci(bt["Agent", "meta"] - bt["Human", "meta"]), "post hoc"])
    for k in CODE:
        G = {c: (pt[c, "meta+" + k] - pt[c, "meta"], bt[c, "meta+" + k] - bt[c, "meta"])
             for c in ("Agent", "Human")}
        for c in G:
            gains.append([name, c, k, G[c][0], *ci(G[c][1])])
        lo, hi = ci(G["Agent"][1] - G["Human"][1])
        v = ("DIFFERENT" if lo > 0 or hi < 0 else
             "SIMILAR" if lo > -0.05 and hi < 0.05 else "UNCERTAIN")
        diffs.append([name, "gain " + k, G["Agent"][0] - G["Human"][0], lo, hi, v])
pd.DataFrame(scores, columns=["test", "cohort", "model", "AUC", "lo", "hi", "PR_AUC"]).to_csv(
    out / "scores.csv", index=False)
pd.DataFrame(gains, columns=["test", "cohort", "code", "gain", "lo", "hi"]).to_csv(
    out / "gains.csv", index=False)
pd.DataFrame(diffs, columns=["test", "quantity", "agent_minus_human", "lo", "hi", "verdict"]).to_csv(
    out / "differences.csv", index=False)
print("done:", version)
