"""Build the agent-versus-human data set from step 05 (optional, see README).

Agent PRs keep the diffs of AIDev; human PRs use the diffs from Git.
Writes human_frame.csv, human_term_counts.npz and human_unixcoder.npz.
"""
import importlib

import duckdb
import numpy as np
import pandas as pd
from scipy import sparse

from common import DATA, NOT_CODE, NOT_HISTORY, changed_lines, count_terms

con = duckdb.connect()
table = lambda name: f"read_parquet('{DATA / (name + '.parquet')}')"
prs, git = pd.read_pickle(DATA / "git_prs.pkl"), pd.read_pickle(DATA / "git_files.pkl")
human = set(prs[(prs.cohort == "Human") & prs.passes_filter].pr_id)
git = git[git.pr_id.isin(human)]
con.register("agent_ids", prs[prs.cohort == "Agent"][["pr_id"]])
aidev = con.execute(f"""SELECT d.pr_id, sha, filename, additions, deletions, patch
    FROM {table('pr_commit_details')} d JOIN agent_ids a ON a.pr_id = d.pr_id""").df()
commits = con.execute(f"""SELECT c.pr_id, count(*) AS n FROM {table('pr_commits')} c
    JOIN agent_ids a ON a.pr_id = c.pr_id GROUP BY 1""").df().set_index("pr_id").n
task = pd.concat([pd.read_parquet(DATA / f"{t}.parquet", columns=["id", "type"])
                  .astype({"id": "int64"}) for t in ("human_pr_task_type", "pr_task_type")])
task = task.drop_duplicates("id").set_index("id")["type"]

df = prs[(prs.cohort == "Agent") | prs.pr_id.isin(human)].reset_index(drop=True)
df["task"] = task.reindex(df.pr_id).fillna("none").values
size = pd.concat([d.groupby("pr_id").agg(n_added=("additions", "sum"), n_deleted=("deletions", "sum"),
                                         n_files=("filename", "nunique")) for d in (aidev, git)])
df = df.merge(size, left_on="pr_id", right_index=True, how="left")
df["n_commits"] = np.where(df.cohort == "Agent", commits.reindex(df.pr_id).values,
                           df.n_commits.clip(upper=30))
df["review_hours"] = (df.t - df.t0).dt.total_seconds() / 3600

# History from all merged agent and human PRs of the window, strictly before this merge.
window = prs[["pr_id", "repo_id", "t"]].drop_duplicates("pr_id")
window["fix"] = (task.reindex(window.pr_id) == "fix").values
files = pd.concat([d[["pr_id", "filename"]] for d in (aidev, git)]).drop_duplicates()
files = files[~files.filename.str.lower().str.contains(NOT_HISTORY)].merge(window, on="pr_id")
con.register("w", window)
con.register("f", df[["pr_id", "repo_id", "t"]])
con.register("touched", files)
repo = con.execute("""SELECT f.pr_id, count(*) AS repo_prs_90d,
    sum(CASE WHEN w.fix THEN 1 ELSE 0 END) AS repo_fixes_90d
    FROM f JOIN w ON w.repo_id = f.repo_id AND w.t < f.t AND w.t >= f.t - INTERVAL 90 DAY
    GROUP BY 1""").df()
same = con.execute("""SELECT x.pr_id, count(DISTINCT z.pr_id) AS file_prs_30d,
    count(DISTINCT CASE WHEN z.fix THEN z.pr_id END) AS file_fixes_30d
    FROM touched x JOIN touched z ON z.repo_id = x.repo_id AND z.filename = x.filename
    AND z.t < x.t AND z.t >= x.t - INTERVAL 30 DAY GROUP BY 1""").df()
df = df.merge(repo, on="pr_id", how="left").merge(same, on="pr_id", how="left")


def code_text(d, from_git):
    d = d[d.patch.notna() & ~d.filename.str.lower().str.contains(NOT_CODE)]
    if from_git:                          # GitHub leaves out patches of very large files
        d = d[d.additions + d.deletions <= 3000]
    return d.sort_values(["filename", "sha"]).groupby("pr_id").patch.agg(
        lambda p: changed_lines("\n".join(x[:20000] for x in p)[:200000]))


text = pd.concat([code_text(aidev, False), code_text(git, True)]).reindex(df.pr_id).fillna("")
columns = ["pr_id", "repo_id", "repo", "number", "cohort", "t", "t0", "y", "task", "n_added",
           "n_deleted", "n_files", "n_commits", "review_hours", "repo_prs_90d", "repo_fixes_90d",
           "file_prs_30d", "file_fixes_30d", "passes_filter"]
df[columns].to_csv(DATA / "human_frame.csv", index=False)
sparse.save_npz(DATA / "human_term_counts.npz", count_terms(text))
embed = importlib.import_module("02_embed_unixcoder").embed
np.savez_compressed(DATA / "human_unixcoder.npz", pr_id=df.pr_id.values,
                    emb=embed(list(text)).astype("float32"))
print(df.groupby("cohort").y.agg(["size", "sum"]))
