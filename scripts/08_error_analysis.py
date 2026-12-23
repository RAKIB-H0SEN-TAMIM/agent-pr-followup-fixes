"""RQ4: errors when the top 20% of PRs are flagged, and where the two models disagree."""
import numpy as np
import pandas as pd

from common import RESULTS, load_agent_data

df, _, _ = load_agent_data()
P = pd.read_csv(RESULTS / "released" / "predictions_unseen.csv")
assert (P["id"].values == df["id"].values).all()
pos, lines = df.y.values == 1, np.expm1(df.n_added) + np.expm1(df.n_deleted)
wire, small = df.chronicle_wire.values == 1, (lines <= 10.5).values
rank = {m: P[m].rank(pct=True).values * 100 for m in ("meta", "meta+unixcoder")}
flag = {m: r > 80 for m, r in rank.items()}
fn = {m: pos & ~f for m, f in flag.items()}
shift = pd.Series(np.abs(rank["meta+unixcoder"] - rank["meta"]))
top = (shift.rank(ascending=False, method="first") <= 225).values
a, b = fn["meta"], fn["meta+unixcoder"]
rows = [["flagged"] + [int(f.sum()) for f in flag.values()],
        ["false negatives"] + [int(f.sum()) for f in fn.values()],
        ["false positives"] + [int((~pos & f).sum()) for f in flag.values()],
        ["false negatives, at most 10 changed lines"] + [int((f & small).sum()) for f in fn.values()],
        ["false negatives, Chronicle-Wire"] + [int((f & wire).sum()) for f in fn.values()]]
t = pd.DataFrame(rows, columns=["item", "metadata", "metadata+unixcoder"])
t.to_csv(RESULTS / "errors.csv", index=False)
s = {"shared false negatives": (a & b).sum(), "recovered by UniXcoder": (a & ~b).sum(),
     "lost by UniXcoder": (~a & b).sum(), "lost, Chronicle-Wire": (~a & b & wire).sum(),
     "largest rank moves": top.sum(), "largest rank moves, Chronicle-Wire": (top & wire).sum(),
     "smallest move in that set": round(shift[top].min(), 1),
     "positives with at most 10 changed lines": (pos & small).sum()}
pd.Series(s, name="value").to_csv(RESULTS / "error_summary.csv", index_label="item")
print(t.to_string(index=False), pd.Series(s).to_string(), sep="\n")
