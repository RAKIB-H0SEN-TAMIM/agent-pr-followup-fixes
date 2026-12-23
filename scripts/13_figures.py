"""Figures 1 and 2 of the paper (version 2), from the saved tables. Writes gains.pdf and within.pdf."""
import matplotlib.pyplot as plt
import pandas as pd

from common import RESULTS

plt.rcParams.update({"font.size": 8.5, "axes.labelsize": 8.5, "xtick.labelsize": 7.5, "ytick.labelsize": 7.5,
                     "legend.fontsize": 8, "legend.frameon": False, "axes.spines.top": False,
                     "axes.spines.right": False, "pdf.fonttype": 42})
A = RESULTS / "added_checks"
G = {v: pd.read_csv(RESULTS / v / "gains.csv") for v in
     ("released", "drop35", "docs_to_negative", "drop_chronicle_wire")}
episodes = pd.read_csv(A / "episode_weighted.csv").query("labels=='released' and test=='unseen' and row=='vs_meta'")
GROUPS = [("Unseen repositories", [("All PRs (primary)", "released", "unseen"),
                                   ("Each fix episode counted once*", None, None),
                                   ("Without Codex", "released", "unseen_no_codex"),
                                   ("Codex only", "released", "unseen_codex")]),
          ("Later time period", [("Strict 30-day gap", "released", "time_strict"), ("No gap", "released", "time_simple")]),
          ("Unseen, changed labels*", [("Drop 35 revert-only", "drop35", "unseen"),
                                       ("32 documentation reverts to negative", "docs_to_negative", "unseen"),
                                       ("Drop Chronicle-Wire", "drop_chronicle_wire", "unseen")]),
          ("Splits that share repositories", [("Fix-PR grouped", "released", "fix_group"), ("Random", "released", "random")])]
CODE = [("meta+unixcoder", "UniXcoder", "#0B4F8A", "o", -0.17), ("meta+tfidf", "TF-IDF", "#C8640A", "s", 0.17)]

fig, ax = plt.subplots(figsize=(5.0, 4.3), layout="constrained")
height, ticks, names = 0, [], []
for group, items in GROUPS:
    ax.text(-0.02, height, group, transform=ax.get_yaxis_transform(), ha="right", va="center", fontsize=8, fontweight="bold")
    height += 1
    for name, variant, test in items:
        for model, label, colour, marker, shift in CODE:
            if variant is None:
                value, lo, hi = episodes[episodes.model == model].iloc[0][["value", "lo", "hi"]]
            else:
                value, lo, hi = G[variant].query("metric=='AUC' and test==@test and model==@model").iloc[0][["vs_meta", "lo", "hi"]]
            ax.plot([lo, hi], [height + shift] * 2, color=colour, lw=1.3)
            ax.plot(value, height + shift, marker, color=colour, ms=4.2, label=None if ticks else label)
        ticks.append(height)
        names.append(name)
        height += 1
    height += 0.25
ax.axvline(0, color="#444444", lw=0.9)
ax.axvline(0.05, color="#444444", lw=0.9, ls=":")
ax.set_yticks(ticks, names)
ax.set_ylim(height - 0.3, -0.6)
ax.set_xlim(-0.105, 0.108)
ax.set_xlabel("Gain in ROC-AUC from adding code to metadata")
ax.grid(axis="x", color="#E3E3E3", lw=0.6)
ax.set_axisbelow(True)
fig.legend(loc="outside upper right", ncols=2)
fig.savefig("gains.pdf")

inside = pd.read_csv(A / "within_repository_followup.csv").query("labels=='released' and min_prs==2").set_index("item")
pooled = pd.read_csv(RESULTS / "released" / "scores.csv").query("test=='unseen' and metric=='AUC'").set_index("model")
count = pd.read_csv(A / "line_count_pooled.csv").iloc[0]
ROWS = [("All metadata", "meta", "all metadata"), ("Metadata + UniXcoder", "meta+unixcoder", "metadata + UniXcoder"),
        ("Size + effort", "effort", "size + effort"), ("UniXcoder only", "unixcoder_only", "UniXcoder only"),
        ("TF-IDF only", "tfidf_only", "TF-IDF only"), ("Changed lines (no training)", None, "lines changed")]
fig, ax = plt.subplots(figsize=(4.4, 2.7), layout="constrained")
for k, (_, model, item) in enumerate(ROWS):
    p, q = (count if model is None else pooled.loc[model]), inside.loc[item]
    ax.plot([p.lo, p.hi], [k - 0.17] * 2, color="#6B6B6B", lw=1.2)
    ax.plot(p.value, k - 0.17, "o", mfc="white", mec="#6B6B6B", ms=4.8, label=None if k else "Pooled over all PRs")
    ax.plot([q.lo, q.hi], [k + 0.17] * 2, color="#0B4F8A", lw=1.6)
    ax.plot(q.value, k + 0.17, "s", color="#0B4F8A", ms=4.6, label=None if k else "Mean inside repositories")
ax.axvline(0.5, color="#444444", lw=0.9, ls="--")
ax.set_yticks(range(len(ROWS)), [r[0] for r in ROWS])
ax.set_ylim(5.6, -0.6)
ax.set_xlabel("ROC-AUC (0.5 = chance)")
ax.grid(axis="x", color="#E3E3E3", lw=0.6)
ax.set_axisbelow(True)
fig.legend(loc="outside upper right", ncols=2)
fig.savefig("within.pdf")
print("done")
