"""RQ1-RQ3: all agent PR results.

Usage: python 03_agent_analysis.py [released | drop35 | docs_to_negative | drop_chronicle_wire]
Predictions are saved per test, so an interrupted run continues where it stopped.
"""
import sys

import numpy as np
import pandas as pd

from common import (KEYS, METRICS, RESULTS, ci, cluster_boots, load_agent_data, verdict_paper,
                    verdict_script)

variant = sys.argv[1] if len(sys.argv) > 1 else "released"
out = RESULTS / variant
out.mkdir(parents=True, exist_ok=True)
df, _, study = load_agent_data()
g, codex = df["repo_id"].values, (df["agent"] == "OpenAI_Codex").values
assert codex.sum() == 2049

rows_all = np.arange(len(df))
if variant == "drop35":
    rows_all = np.where(df["revert_only"] == 0)[0]
elif variant == "docs_to_negative":
    study.y = np.where((df["revert_only"] == 1) & (df["task"] == "docs"), 0, study.y)
elif variant == "drop_chronicle_wire":
    rows_all = np.where(df["chronicle_wire"] == 0)[0]
elif variant != "released":
    sys.exit(f"unknown variant: {variant}")
y = study.y
print(variant, "| PRs", len(rows_all), "| positives", y[rows_all].sum(), flush=True)


def time_split(gap_days, repeats=10):
    """Train on the first 70% of the period, test on the rest."""
    cut = df["t"].quantile(0.70)
    train = np.where((df["t"] + pd.Timedelta(days=gap_days) <= cut) & (df["t"] < cut))[0]
    test = np.where(df["t"] >= cut)[0]
    print(f"  cut {cut} | train {len(train)} ({y[train].sum()} positive, "
          f"{codex[train].sum()} Codex) | test {len(test)} ({y[test].sum()} positive)")
    res = {k: np.full(len(y), np.nan) for k in KEYS}
    for k in KEYS:
        res[k][test] = 0
    for seed in range(repeats):
        for k, p in study.fit_predict(train, test, g, seed).items():
            res[k][test] += p / repeats
    return res


jobs = {"unseen": lambda: study.cross_validate(rows_all, g)}
if variant in ("released", "drop35"):
    jobs["random"] = lambda: study.cross_validate(rows_all, None)
    jobs["fix_group"] = lambda: study.cross_validate(rows_all, df["fix_group"].values)
if variant == "released":
    jobs["unseen_no_codex"] = lambda: study.cross_validate(np.where(~codex)[0], g)
    jobs["unseen_codex"] = lambda: study.cross_validate(np.where(codex)[0], g)
    jobs["time_strict"] = lambda: time_split(30)
    jobs["time_simple"] = lambda: time_split(0)

pred = {}
for name, job in jobs.items():
    path = out / f"predictions_{name}.csv"
    if not path.exists():
        print("running", name, flush=True)
        pd.DataFrame(job()).assign(id=df["id"], y=y, repo_id=g).to_csv(path, index=False)
    pred[name] = pd.read_csv(path)

value, boot, scores, gains, gaps = {}, {}, [], [], []
for name, P in pred.items():
    rows = np.where(P["meta"].notna())[0]
    boots = cluster_boots(rows, g, y)
    for metric, f in METRICS.items():
        for k in KEYS:
            p = P[k].values
            value[name, metric, k] = f(y[rows], p[rows])
            boot[name, metric, k] = np.array([f(y[b], p[b]) for b in boots])
            scores.append([name, metric, k, value[name, metric, k], *ci(boot[name, metric, k])])

        def difference(a, b):
            return (value[name, metric, a] - value[name, metric, b],
                    *ci(boot[name, metric, a] - boot[name, metric, b]))
        gains.append([name, metric, "effort_minus_meta", *difference("effort", "meta"),
                      np.nan, np.nan, np.nan, "", ""])
        for new in KEYS[4:]:
            m, e = difference(new, "meta"), difference(new, "effort")
            rules = [f(m[1], m[2], e[1]) if metric == "AUC" else ""
                     for f in (verdict_script, verdict_paper)]
            gains.append([name, metric, new, *m, *e, *rules])
if "random" in pred:
    for metric in METRICS:
        for hi, lo in [("random", "unseen"), ("random", "fix_group"), ("fix_group", "unseen")]:
            for k in KEYS[2:]:                         # drop beyond the drop of metadata
                est = (value[hi, metric, k] - value[lo, metric, k]
                       - value[hi, metric, "meta"] + value[lo, metric, "meta"])
                b = (boot[hi, metric, k] - boot[lo, metric, k]
                     - boot[hi, metric, "meta"] + boot[lo, metric, "meta"])
                gaps.append([metric, f"{hi} - {lo}", k, est, *ci(b)])
pd.DataFrame(scores, columns=["test", "metric", "model", "value", "lo", "hi"]).to_csv(
    out / "scores.csv", index=False)
pd.DataFrame(gains, columns=["test", "metric", "model", "vs_meta", "lo", "hi", "vs_effort",
                             "lo_effort", "hi_effort", "verdict", "verdict_paper"]).to_csv(
    out / "gains.csv", index=False)
pd.DataFrame(gaps, columns=["metric", "gap", "model", "beyond_metadata", "lo", "hi"]).to_csv(
    out / "split_gaps.csv", index=False)
print("done:", variant)
