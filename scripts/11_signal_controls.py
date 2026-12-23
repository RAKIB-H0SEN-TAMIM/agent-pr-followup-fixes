"""Noise control and planted signal. Rules: ADDED_CHECKS_PLAN.md, items 5 and 6.

Usage: python 11_signal_controls.py noise   FIRST LAST     (draw numbers, LAST excluded)
       python 11_signal_controls.py planted FIRST LAST
Every draw appends one row per model to added_checks/controls_<kind>_<FIRST>.csv.
"""
import sys

import numpy as np
import pandas as pd
from scipy.stats import norm

from common import RESULTS, booster, ci, cluster_boots, folds, load_agent_data, roc_auc_score, verdict_paper

kind, first, last = sys.argv[1], int(sys.argv[2]), int(sys.argv[3])
LEVELS = [0.50, 0.55, 0.60, 0.65, 0.70, 0.75]
df, _, study = load_agent_data()
y, g, rows = study.y, df["repo_id"].values, np.arange(len(df))
P = pd.read_csv(RESULTS / "released" / "predictions_unseen.csv")
assert (P["id"].values == df["id"].values).all()
SPLITS = [(s, a, b) for s in range(10) for a, b in folds(5, rows, y, g, s)]
_, repo = np.unique(g, return_inverse=True)
boots = cluster_boots(rows, g, y)
W = np.array([np.bincount(b, minlength=len(y)) for b in boots], float)


def boot_auc(p):
    """ROC-AUC of every bootstrap sample (ties count one half)."""
    _, level = np.unique(p, return_inverse=True)
    o = np.argsort(level, kind="stable")
    start = np.r_[0, np.flatnonzero(np.diff(level[o])) + 1]
    pos = np.add.reduceat((W * (y == 1))[:, o], start, axis=1)
    neg = np.add.reduceat((W * (y == 0))[:, o], start, axis=1)
    below = np.cumsum(neg, 1) - neg
    return (pos * (below + neg / 2)).sum(1) / (pos.sum(1) * neg.sum(1))


def clustering(score):
    """Share of the variance of a score among negatives that lies between repositories (ANOVA ICC)."""
    s, r = score[y == 0], repo[y == 0]
    n = np.bincount(r)[np.unique(r)]
    mean = pd.Series(s).groupby(r).mean().values
    k, N = len(n), len(s)
    msb = (n * (mean - s.mean()) ** 2).sum() / (k - 1)
    msw = ((s - pd.Series(s).groupby(r).transform("mean").values) ** 2).sum() / (N - k)
    n0 = (N - (n ** 2).sum() / N) / (k - 1)
    return max(0.0, (msb - msw) / (msb + (n0 - 1) * msw))


boot_meta, boot_effort = boot_auc(P["meta"].values), boot_auc(P["effort"].values)
auc_meta, auc_effort = roc_auc_score(y, P["meta"]), roc_auc_score(y, P["effort"])
check = np.array([roc_auc_score(y[b], P["meta"].values[b]) for b in boots[:20]])
assert np.allclose(check, boot_meta[:20])
real = P["unixcoder_only"].values
icc = clustering(np.log(real / (1 - real)))
print("clustering of the real UniXcoder score", round(icc, 3), flush=True)


def report(draw, level, p, alone):
    b = boot_auc(p)
    m, e = ci(b - boot_meta), ci(b - boot_effort)
    a = roc_auc_score(y, p)
    return [kind, draw, level, alone, a, a - auc_meta, *m, a - auc_effort, *e, verdict_paper(*m, e[0])]


out = RESULTS / "added_checks"
out.mkdir(exist_ok=True)
path, res = out / f"controls_{kind}_{first}.csv", []
COLS = ["control", "draw", "level", "score_auc", "model_auc", "vs_meta", "lo", "hi", "vs_effort",
        "lo_effort", "hi_effort", "verdict"]
M, E = study.M, study.E
for draw in range(first, last):
    rng = np.random.default_rng(1000 + draw)
    if kind == "noise":
        study.E = E[rng.permutation(len(E))]
        p, alone = np.zeros(len(y)), np.zeros(len(y))
        for s, a, b in SPLITS:
            oof = np.zeros(len(a))
            for i, j in folds(3, a, y, g, 0):
                oof[j] = study.code_logit("unixcoder", a[i], a[j])
            t = study.code_logit("unixcoder", a, b)
            p[b] += booster(0).fit(np.c_[M[a], oof], y[a]).predict_proba(np.c_[M[b], t])[:, 1] / 10
            alone[b] += t / 10
        res.append(report(draw, np.nan, p, roc_auc_score(y, alone)))
    else:
        noise = (np.sqrt(icc) * rng.standard_normal(repo.max() + 1)[repo]
                 + np.sqrt(1 - icc) * rng.standard_normal(len(y)))
        for level in LEVELS:
            score = noise + np.sqrt(2) * norm.ppf(level) * y
            p = np.zeros(len(y))
            for s, a, b in SPLITS:
                p[b] += (booster(0).fit(np.c_[M[a], score[a]], y[a])
                         .predict_proba(np.c_[M[b], score[b]])[:, 1] / 10)
            res.append(report(draw, level, p, roc_auc_score(y, score)))
    pd.DataFrame(res, columns=COLS).to_csv(path, index=False)
    print(kind, draw, "done", flush=True)

if kind == "planted":                                  # summary over all saved draws
    t = pd.concat([pd.read_csv(f) for f in sorted(out.glob("controls_planted_*.csv"))])
    rows = [[lv, len(k), k.score_auc.mean(), k.vs_meta.mean(), k.vs_meta.min(), k.vs_meta.max(), k.vs_effort.mean(),
             (k.lo > 0).sum(), (k.hi < 0.05).sum(), (k.verdict == "HELPS").sum(),
             (k.verdict == "NO LARGE GAIN").sum(), k.verdict.str.startswith("UNC").sum()]
            for lv, k in t.groupby("level")]
    pd.DataFrame(rows, columns=["level", "draws", "score_auc", "gain", "min", "max", "gain_vs_effort", "lower_above_0",
                                "upper_below_0.05", "HELPS", "NO_LARGE_GAIN", "UNCERTAIN"]).to_csv(
        out / "planted_signal_summary.csv", index=False)
