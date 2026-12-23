"""Download AIDev (pinned) and the released labels; build metadata and code text.

Writes agent_metadata.csv and agent_code_text.parquet to B1_DATA.
"""
import urllib.request

import duckdb
import numpy as np
import pandas as pd

from common import (AIDEV_REVISION, DATA, LABEL_COMMIT, NOT_CODE, NOT_HISTORY, NUMERIC,
                    changed_lines)

TABLES = ["pull_request", "repository", "pr_commits", "pr_commit_details", "pr_reviews",
          "pr_comments", "pr_review_comments_v2", "pr_task_type", "human_pull_request",
          "human_pr_task_type"]
LABELS = ("https://raw.githubusercontent.com/wannita901/pr-fix-authorship/"
          f"{LABEL_COMMIT}/data/digests/")
con = duckdb.connect()
for t in TABLES:
    path = DATA / f"{t}.parquet"
    if not path.exists():
        print("downloading", t, flush=True)
        urllib.request.urlretrieve("https://huggingface.co/datasets/hao-li/AIDev/resolve/"
                                   f"{AIDEV_REVISION}/{t}.parquet", path)
    con.execute(f"CREATE VIEW {t} AS SELECT * FROM read_parquet('{path}')")
for name in ["rq2_fixer_frame.csv", "rq1_survival_frame.csv"]:
    if not (DATA / name).exists():
        urllib.request.urlretrieve(LABELS + name, DATA / name)

# --- study frame: merged PRs, at least 500 stars, full 30-day window
con.execute("""CREATE TABLE m AS
SELECT p.id, p.repo_id, p.agent, TRY_CAST(p.merged_at AS TIMESTAMP) AS t,
       TRY_CAST(p.created_at AS TIMESTAMP) AS t0, r.stars, COALESCE(k.task, 'none') AS task
FROM pull_request p
JOIN (SELECT id, any_value(stars) AS stars FROM repository GROUP BY id) r ON r.id = p.repo_id
LEFT JOIN (SELECT id, any_value("type") AS task FROM pr_task_type GROUP BY id) k ON k.id = p.id
WHERE p.merged_at IS NOT NULL""")
con.execute("""CREATE TABLE f AS SELECT * FROM m WHERE stars >= 500
AND t + INTERVAL 30 DAY <= (SELECT max(t) FROM m WHERE stars >= 500)""")
df = con.execute("SELECT * FROM f ORDER BY id").df()
labels = pd.read_csv(DATA / "rq2_fixer_frame.csv")
df["y"] = df["id"].isin(set(labels[labels.in_frame == 1].p_id)).astype(int)
assert (len(df), df["y"].sum(), df["repo_id"].nunique()) == (4505, 203, 606)


def add(sql):
    global df
    df = df.merge(con.execute(sql).df(), on="id", how="left")


# --- size and effort; reviews and comments only up to the merge
add("""SELECT pr_id AS id, sum(COALESCE(additions, 0)) AS n_added,
       sum(COALESCE(deletions, 0)) AS n_deleted, count(DISTINCT filename) AS n_files
       FROM pr_commit_details GROUP BY pr_id""")
add("SELECT pr_id AS id, count(*) AS n_commits FROM pr_commits GROUP BY pr_id")
review_time = next(c for c in ("submitted_at", "created_at")
                   if c in con.execute("DESCRIBE pr_reviews").df()["column_name"].tolist())
add(f"""SELECT f.id, count(*) AS n_rev FROM f JOIN pr_reviews x ON x.pr_id = f.id
        AND TRY_CAST(x.{review_time} AS TIMESTAMP) <= f.t GROUP BY f.id""")
add("""SELECT f.id, count(*) AS n_com FROM f JOIN pr_comments x ON x.pr_id = f.id
       AND TRY_CAST(x.created_at AS TIMESTAMP) <= f.t GROUP BY f.id""")
add("""SELECT f.id, count(*) AS n_inl FROM f JOIN pr_reviews r ON r.pr_id = f.id
       JOIN pr_review_comments_v2 x ON x.pull_request_review_id = r.id
       AND TRY_CAST(x.created_at AS TIMESTAMP) <= f.t GROUP BY f.id""")
df["review_hours"] = (df["t"] - df["t0"]).dt.total_seconds() / 3600

# --- history: only PRs merged strictly before this one
add("""SELECT f.id, count(*) AS repo_prs_90d,
       sum(CASE WHEN m.task = 'fix' THEN 1 ELSE 0 END) AS repo_fixes_90d
       FROM f JOIN m ON m.repo_id = f.repo_id AND m.t < f.t AND m.t >= f.t - INTERVAL 90 DAY
       GROUP BY f.id""")
con.execute(f"""CREATE TABLE touched AS
SELECT DISTINCT d.pr_id, m.repo_id, m.t, m.task, d.filename
FROM pr_commit_details d JOIN m ON m.id = d.pr_id
WHERE d.filename IS NOT NULL AND NOT regexp_matches(lower(d.filename), '{NOT_HISTORY}')""")
add("""SELECT x.pr_id AS id, count(DISTINCT z.pr_id) AS file_prs_30d,
       count(DISTINCT CASE WHEN z.task = 'fix' THEN z.pr_id END) AS file_fixes_30d
       FROM touched x JOIN f ON f.id = x.pr_id
       JOIN touched z ON z.repo_id = x.repo_id AND z.filename = x.filename
       AND z.t < x.t AND z.t >= x.t - INTERVAL 30 DAY GROUP BY x.pr_id""")
df[NUMERIC] = np.log1p(df[NUMERIC].astype(float).fillna(0).clip(lower=0))
dummies = pd.get_dummies(df[["agent", "task"]], dtype=float)
dummies.columns = [f"cat{i}" for i in range(dummies.shape[1])]
df = pd.concat([df, dummies], axis=1)

# --- fix episodes: connected components of the PR - fix PR graph
parent = {}


def root(x):
    parent.setdefault(x, x)
    while parent[x] != x:
        x = parent[x]
    return x


pairs = labels[labels.in_frame == 1]
for p, q in zip(pairs.p_id, pairs.q_id):
    parent[root(p)] = root(q)
df["fix_group"] = [root(i) if i in parent else i for i in df["id"]]
assert df.loc[df.y == 1, "fix_group"].nunique() == 117

# --- revert-only positives: every linked fix PR has a title with a word starting "revert"
titles = pd.concat([pd.read_parquet(DATA / f"{t}.parquet", columns=["id", "title"])
                    for t in ("pull_request", "human_pull_request")]).drop_duplicates("id")
is_revert = pairs.q_id.map(titles.set_index("id")["title"]).str.contains(
    r"\brevert", case=False, na=False)
only = is_revert.groupby(pairs.p_id).all()
df["revert_only"] = df["id"].isin(only[only].index).astype(int)
chronicle = con.execute("""SELECT any_value(id) FROM repository
                           WHERE url LIKE '%OpenHFT/Chronicle-Wire'""").fetchall()[0][0]
df["chronicle_wire"] = (df["repo_id"] == chronicle).astype(int)
assert (df.revert_only.sum(), (df.revert_only & (df.task == "docs")).sum(),
        df.chronicle_wire.sum()) == (35, 32, 152)
df.to_csv(DATA / "agent_metadata.csv", index=False)

# --- code text: added and removed lines
con.register("ids", df[["id"]])
text = con.execute(f"""SELECT d.pr_id AS id, left(string_agg(left(d.patch, 20000), chr(10)
       ORDER BY d.filename, d.sha), 200000) AS diff
FROM pr_commit_details d JOIN ids ON ids.id = d.pr_id
WHERE d.patch IS NOT NULL AND NOT regexp_matches(lower(d.filename), '{NOT_CODE}')
GROUP BY d.pr_id""").df()
out = df[["id"]].merge(text, on="id", how="left")
out["text"] = out.pop("diff").map(changed_lines)
con.register("out", out)
con.execute(f"COPY out TO '{DATA / 'agent_code_text.parquet'}' (FORMAT parquet)")
print("PRs", len(df), "| positives", df.y.sum(), "| no code text", (out.text == "").sum())
