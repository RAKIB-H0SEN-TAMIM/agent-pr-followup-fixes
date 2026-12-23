"""Compare the numbers printed for the post hoc checks (paper, version 2) with the saved tables.

Usage: python verify_added_checks.py            (saved tables in expected/)
       python verify_added_checks.py ../results (tables of a new run)
"""
import sys
from pathlib import Path

import pandas as pd

package = Path(__file__).resolve().parent.parent
folder = Path(sys.argv[1]) if len(sys.argv) > 1 else package / "expected"
D = folder / "added_checks"
ew, wr, wf, inf, tri, ctl, lp = [pd.read_csv(D / f"{n}.csv") for n in (
    "episode_weighted", "within_repository", "within_repository_followup", "influence", "triage",
    "planted_signal_summary", "line_count_pooled")]
bad = n = 0


def check(name, got, printed, digits=3):
    """The printed value must be the saved value rounded to `digits`."""
    global bad, n
    got, printed = list(got), list(printed)
    for g, p in zip(got, printed, strict=True):
        n += 1
        if abs(g - p) > 0.5 * 10 ** -digits + 1e-9:
            bad += 1
            print("MISMATCH", name, g, p)


def episodes(model, row):
    return ew.query("labels=='released' and test=='unseen' and model==@model and row==@row").iloc[0][["value", "lo", "hi"]]


def inside(item, size=2, labels="released"):
    return wf[(wf.labels == labels) & (wf.min_prs == size) & (wf["item"] == item)].iloc[0][["value", "lo", "hi"]]


check("episode UniXcoder", episodes("meta+unixcoder", "vs_meta"), (0.003, -0.010, 0.013))
check("episode UniXcoder, effort", episodes("meta+unixcoder", "vs_effort"), (-0.013, -0.051, 0.018))
check("episode TF-IDF", episodes("meta+tfidf", "vs_meta"), (0.006, -0.002, 0.015))
check("episode TF-IDF, effort", episodes("meta+tfidf", "vs_effort"), (-0.010, -0.046, 0.022))
check("episode baselines", [episodes("meta", "score").iloc[0], episodes("effort", "score").iloc[0]], (0.628, 0.644))
for item, printed in {
        "all metadata": (0.534, 0.459, 0.606), "size + effort": (0.588, 0.505, 0.665),
        "UniXcoder only": (0.631, 0.554, 0.702), "TF-IDF only": (0.622, 0.547, 0.691),
        "metadata + UniXcoder": (0.536, 0.457, 0.614), "lines changed": (0.657, 0.588, 0.721),
        "UniXcoder only minus all metadata": (0.097, 0.023, 0.175),
        "UniXcoder only minus size + effort": (0.043, -0.042, 0.129),
        "lines changed minus all metadata": (0.122, 0.061, 0.190),
        "UniXcoder only minus lines changed": (-0.025, -0.115, 0.055),
        "TF-IDF only minus lines changed": (-0.035, -0.110, 0.047),
        "rank average of lines changed and UniXcoder minus lines changed": (0.003, -0.046, 0.047)}.items():
    check(item, inside(item), printed)
check("simple rules", [inside(i).iloc[0] for i in ("commits", "files changed", "not a documentation PR")], (0.605, 0.599, 0.517))
check("at least 10 PRs", inside("lines changed minus all metadata", 10), (0.091, 0.022, 0.165))
check("at least 20 PRs", inside("lines changed minus all metadata", 20), (0.071, -0.010, 0.149))
sizes = wf[(wf.labels == "released") & (wf["item"] == "all metadata")].set_index("min_prs")
check("repositories and positives", sizes.loc[[2, 10, 20], ["repositories", "positives"]].values.ravel(), (66, 203, 47, 177, 31, 152), 0)
check("share of pairs", [100 * inside("share of all pairs that lie inside a repository").iloc[0]], [1.3], 1)
check("permutation p", [inside("permutation p, all metadata").iloc[0]], [0.16], 2)
other = ["drop35", "docs_to_negative", "drop_chronicle_wire"]
line = [inside("lines changed", 2, v).iloc[0] for v in other]
meta = [inside("all metadata", 2, v).iloc[0] for v in other]
check("other labels", [min(line), max(line), min(meta), max(meta)], (0.652, 0.664, 0.536, 0.538))
check("pooled line count", lp.loc[0, ["value", "lo", "hi"]], (0.599, 0.546, 0.646))
w = wr.query("labels=='released' and test=='unseen' and model=='meta' and row=='score'").iloc[0]
check("pairs pooled", w[["pooled_pairs", "pooled_lo", "pooled_hi"]], (0.582, 0.540, 0.633))
w = wr.query("labels=='released' and test=='unseen' and row=='score'").set_index("model").pooled_pairs
check("pairs pooled, other models", [w["meta+unixcoder"], w["effort"]], (0.602, 0.590))
gains = pd.concat([pd.read_csv(folder / v / "gains.csv") for v in
                   ("released", "drop35", "docs_to_negative", "drop_chronicle_wire")]).query("metric=='AUC'")
gains = gains[gains.verdict.notna()]
check("rows where the two verdict columns differ", [(gains.verdict != gains.verdict_paper).sum()], [6], 0)
r = inf.query("labels=='released'").set_index("repo_id")
u, t = r[r.model == "meta+unixcoder"], r[r.model == "meta+tfidf"]
check("without Chronicle-Wire", [u.loc[29301872, "gain_without"]], [0.005])
check("largest other change", [u.drop(29301872).change.abs().max(), t.change.abs().max()], (0.003, 0.004))
for metric, model, row, printed in [
        ("recall_top20_prs", "meta", "score", (0.409, 0.302, 0.514)),
        ("recall_top20_prs", "effort", "score", (0.453, 0.301, 0.541)),
        ("recall_top20_prs", "meta+unixcoder", "vs_meta", (-0.044, -0.125, 0.021)),
        ("recall_20pct_lines", "meta", "score", (0.448, 0.215, 0.570)),
        ("recall_20pct_lines", "meta+unixcoder", "score", (0.369, 0.189, 0.577))]:
    check(metric + " " + model, tri.query("labels=='released' and test=='unseen' and metric==@metric and "
                                          "model==@model and row==@row").iloc[0][["value", "lo", "hi"]], printed)
printed = {0.50: (0.497, 0.002, -0.004, 0.006, 20, 0, 0), 0.55: (0.547, 0.006, -0.004, 0.017, 19, 1, 0),
           0.60: (0.596, 0.020, 0.001, 0.038, 10, 10, 0), 0.65: (0.646, 0.043, 0.013, 0.067, 1, 16, 3),
           0.70: (0.696, 0.072, 0.037, 0.101, 0, 9, 11), 0.75: (0.746, 0.107, 0.070, 0.137, 0, 2, 18)}
for level, p in printed.items():
    check(f"planted {level}", ctl.set_index("level").loc[level, ["score_auc", "gain", "min", "max", "NO_LARGE_GAIN",
                                                                "UNCERTAIN", "HELPS"]], p)
noise = pd.concat([pd.read_csv(f) for f in sorted(D.glob("controls_noise_*.csv"))])
check("noise", [len(noise), noise.vs_meta.mean(), noise.vs_meta.min(), noise.vs_meta.max()], (20, 0.002, -0.003, 0.007))
print(f"{n} printed numbers checked, {bad} mismatches")
sys.exit(bad > 0)
