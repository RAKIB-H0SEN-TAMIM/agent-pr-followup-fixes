"""RQ3: is the share of the drop that comes from shared fix PRs stable under the bootstrap?

Usage: python 09_share_check.py [released | drop35]
"""
import sys

import numpy as np
import pandas as pd

from common import CODE, RESULTS, cluster_boots, roc_auc_score

folder = RESULTS / (sys.argv[1] if len(sys.argv) > 1 else "released")
P = {t: pd.read_csv(folder / f"predictions_{t}.csv") for t in ("random", "fix_group", "unseen")}
y, g = P["unseen"]["y"].values, P["unseen"]["repo_id"].values
rows = np.where(P["unseen"]["meta"].notna())[0]
boots, out = cluster_boots(rows, g, y), []
for kind in CODE:
    def gain(split, b):
        p = P[split]
        return (roc_auc_score(y[b], p["meta+" + kind].values[b])
                - roc_auc_score(y[b], p["meta"].values[b]))
    total = [gain("random", b) - gain("unseen", b) for b in [rows] + boots]
    fix = [gain("random", b) - gain("fix_group", b) for b in [rows] + boots]
    t, f = np.array(total[1:]), np.array(fix[1:])
    out.append([kind, total[0], fix[0], 100 * fix[0] / total[0], t.min(),
                100 * np.mean(f / t > 1)])
t = pd.DataFrame(out, columns=["code", "total_drop", "shared_fix_pr", "share_percent",
                               "smallest_total", "percent_of_samples_with_share_above_100"])
t.to_csv(folder / "share_check.csv", index=False)
print(t.round(4).to_string(index=False))
