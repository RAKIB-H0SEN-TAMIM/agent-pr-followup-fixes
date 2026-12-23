"""Check the saved predictions and tables against the numbers printed in the paper.

1. Every ROC-AUC and PR-AUC in scores.csv is recomputed from the saved predictions.
2. Every number in expected/paper_numbers.csv is looked up in the saved tables, rounded to the
   printed number of decimals and compared. Verdicts are compared as text.
3. Counts of the agent-versus-human data and the error analysis are recomputed.

Usage: python verify_outputs.py [folder]   (default: the saved results in expected/)
"""
import sys
from pathlib import Path

import numpy as np
import pandas as pd
from scipy.stats import fisher_exact
from sklearn.metrics import average_precision_score, roc_auc_score

package = Path(__file__).resolve().parent.parent
folder = Path(sys.argv[1]) if len(sys.argv) > 1 else package / "expected"
failed = 0


def report(what, good, total):
    global failed
    failed += total - good
    print(f"{'OK  ' if good == total else 'FAIL'} {what}: {good} of {total}")


# --- 1. scores from predictions
good = total = 0
for scores in sorted(folder.glob("*/scores.csv")):
    t = pd.read_csv(scores)
    for test, part in t.groupby("test"):
        p = pd.read_csv(scores.parent / f"predictions_{test}.csv")
        for r in part.itertuples():
            q = p[p.cohort == r.cohort] if "cohort" in part else p
            q = q[q[r.model].notna()]
            if "cohort" in part:
                pairs = [(r.AUC, roc_auc_score), (r.PR_AUC, average_precision_score)]
            else:
                pairs = [(r.value, roc_auc_score if r.metric == "AUC" else average_precision_score)]
            for saved, f in pairs:
                total += 1
                good += abs(f(q.y, q[r.model]) - saved) < 1e-6
report("scores recomputed from predictions", good, total)

# --- 2. printed numbers
numbers = pd.read_csv(package / "expected" / "paper_numbers.csv", dtype=str)
tables, wrong = {}, []
for r in numbers.itertuples():
    t = tables.setdefault(r.file, pd.read_csv(folder / r.file))
    row = t
    for condition in r.row.split("; "):
        key, value = condition.split("=", 1)
        row = row[row[key] == value]
    assert len(row) == 1, (r.file, r.row)
    saved = row.iloc[0][r.column]
    if r.kind == "verdict":
        ok = saved == r.printed
    else:
        decimals = len(r.printed.split(".")[1]) if "." in r.printed else 0
        ok = float(f"{saved:.{decimals}f}") == float(r.printed)
    if not ok:
        wrong.append(f"     {r.section} | {r.item} | printed {r.printed}, saved {saved}")
for section, part in numbers.groupby("section", sort=False):
    bad = sum(w.startswith(f"     {section} |") for w in wrong)
    report(section, len(part) - bad, len(part))
print("\n".join(wrong), end="\n" if wrong else "")

# --- 3. counts
h = pd.read_csv(package / "data" / "human_frame.csv")
a, u = h[h.cohort == "Agent"], h[h.cohort == "Human"]
ra, ru = set(a.repo_id), set(u.repo_id)
out = a[~a.passes_filter]
pos, neg = int(out.y.sum()), int((out.y == 0).sum())
p_agent = fisher_exact([[pos, 74 - pos], [neg, 1938 - neg]])[1]
p_human = fisher_exact([[95 - u.y.sum(), u.y.sum()], [3968 - (u.y == 0).sum(), (u.y == 0).sum()]])[1]
e = pd.read_csv(folder / "error_summary.csv", index_col="item")["value"]
m = pd.read_csv(folder / "errors.csv", index_col="item")
checks = {
    "agent PRs and positives": ((len(a), a.y.sum()), (2012, 74)),
    "human PRs and positives": ((len(u), u.y.sum()), (3215, 80)),
    "repositories: agent, human, both, all": ((len(ra), len(ru), len(ra & ru), len(ra | ru)),
                                              (255, 518, 194, 579)),
    "agent PRs removed by the filter": ((len(out), pos, neg), (641, 27, 614)),
    "Fisher p, agent and human removal": ((round(p_agent, 3), round(p_human, 3)), (0.377, 0.251)),
    "false negatives": (tuple(m.loc["false negatives"]), (120, 129)),
    "false positives": (tuple(m.loc["false positives"]), (818, 827)),
    "positives lost and recovered": ((e["lost by UniXcoder"], e["recovered by UniXcoder"]), (13, 4)),
    "lost in Chronicle-Wire": ((e["lost, Chronicle-Wire"],), (10,)),
    "largest rank moves, Chronicle-Wire": ((e["largest rank moves"],
                                            e["largest rank moves, Chronicle-Wire"]), (225, 134)),
}
for what, (found, printed) in checks.items():
    same = np.allclose(np.array(found, float), np.array(printed, float))
    report(f"{what} {printed}", int(same), 1)
print("ALL CHECKS PASSED" if not failed else f"{failed} CHECKS FAILED")
sys.exit(failed > 0)
