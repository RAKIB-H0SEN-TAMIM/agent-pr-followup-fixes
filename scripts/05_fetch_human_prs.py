"""Rebuild commits and diffs of the shared-window PRs from Git (slow, needs network and disk).

Optional: the package ships what step 07 needs. Repositories can be deleted, renamed or
force-pushed, so a new run can give slightly different data.
Usage: python 05_fetch_human_prs.py [workers]
Writes git_prs.pkl (one row per PR) and git_files.pkl (one row per commit and file).
"""
import os
import re
import subprocess
import sys
from concurrent.futures import ThreadPoolExecutor

import numpy as np
import pandas as pd

from common import DATA

WORK = DATA / "git"
(WORK / "clones").mkdir(parents=True, exist_ok=True)
(WORK / "out").mkdir(exist_ok=True)
ENV = {**os.environ, "GIT_TERMINAL_PROMPT": "0", "LC_ALL": "C"}
FETCH = ["fetch", "-q", "--no-tags", "--filter=blob:none"]


def shared_window():
    """PRs of the label study's cross-cohort frame with a full 30-day window."""
    frame = pd.read_csv(DATA / "rq1_survival_frame.csv")
    parts = []
    for cohort, table in (("Human", "human_pull_request"), ("Agent", "pull_request")):
        p = pd.read_parquet(DATA / f"{table}.parquet",
                            columns=["id", "number", "html_url", "merged_at", "created_at"])
        p = p[p.merged_at.notna()].drop_duplicates("id").rename(columns={"id": "pr_id"})
        parts.append(frame[frame.cohort == cohort].merge(p, on="pr_id", how="left"))
    d = pd.concat(parts, ignore_index=True)
    for new, old in (("t", "merged_at"), ("t0", "created_at")):
        d[new] = pd.to_datetime(d[old], utc=True).dt.tz_localize(None)
    end = d.loc[d.cohort == "Human", "t"].max()
    d = d[d.t + pd.Timedelta(days=30) <= end].reset_index(drop=True)
    d["y"] = ((d.ver_event == 1) & (d.ver_time <= 30)).astype(int)
    d["repo"] = d.html_url.str.extract(r"github\.com/([^/]+/[^/]+)/pull/")[0]
    return d[["pr_id", "repo_id", "repo", "number", "cohort", "t", "t0", "y"]]


def git(folder, *args, ok=True, timeout=900):
    r = subprocess.run(["git", "-C", str(folder), "-c", "core.quotepath=off", "-c", "gc.auto=0",
                        *args], env=ENV, capture_output=True, timeout=timeout)
    if ok and r.returncode:
        raise RuntimeError(r.stderr.decode(errors="replace")[-300:])
    return r.stdout.decode(errors="replace") if ok else r


def parse_log(text):
    """Split `git log -p` into one record per commit and file."""
    out, sha, cur, in_hunk = [], None, None, False
    for line in text.split("\n"):
        if line.startswith("\x01C "):
            sha, cur = line[3:], None
        elif line.startswith("diff --git "):
            m = re.match(r"diff --git a/(.*) b/(.*)$", line)
            cur = dict(sha=sha, filename=m.group(2) if m else line, additions=0, deletions=0,
                       lines=[], size=0)
            out.append(cur)
            in_hunk = False
        elif cur is not None:
            in_hunk = in_hunk or line.startswith("@@")
            if in_hunk:
                cur["additions"] += line[:1] == "+"
                cur["deletions"] += line[:1] == "-"
                if cur["size"] < 20000:
                    cur["lines"].append(line)
                    cur["size"] += len(line) + 1
    for c in out:
        c["patch"] = "\n".join(c.pop("lines"))[:20000] or None
        del c["size"]
    return out


def clone(name, numbers):
    folder = WORK / "clones" / name.replace("/", "__")
    if (folder / "COMPLETE").exists():
        return folder
    folder.mkdir(exist_ok=True)
    git(folder, "init", "-q")
    git(folder, "remote", "add", "origin", "https://github.com/" + name, ok=False)
    since = ["--shallow-since=2024-07-01"]
    if git(folder, *FETCH, *since, "origin", "+HEAD:refs/b/main", ok=False).returncode:
        since = []
        git(folder, *FETCH, "origin", "+HEAD:refs/b/main")
    refs = [f"+refs/pull/{n}/head:refs/p/{n}" for n in numbers]
    for i in range(0, len(refs), 60):
        if git(folder, *FETCH, *since, "origin", *refs[i:i + 60], ok=False).returncode:
            for r in refs[i:i + 60]:
                if git(folder, *FETCH, *since, "origin", r, ok=False).returncode:
                    git(folder, *FETCH, "--depth=60", "origin", r, ok=False)
    # A missing merge base can come from the shallow clone: fetch the full history then.
    lost = [n for n in numbers if git(folder, "merge-base", f"refs/p/{n}", "refs/b/main",
                                      ok=False).returncode]
    if lost and (folder / ".git" / "shallow").exists():
        git(folder, *FETCH, "--unshallow", "origin", "+HEAD:refs/b/main",
            *[f"+refs/pull/{n}/head:refs/p/{n}" for n in lost], ok=False)
    (folder / "COMPLETE").touch()
    return folder


def own_commits(folder, ref, created):
    """The PR's own commits, by how the PR reached the default branch."""
    if git(folder, "merge-base", "--is-ancestor", ref, "refs/b/main", ok=False).returncode:
        base, how = "refs/b/main", "open"                       # squash or rebase merge
    else:
        chain = git(folder, "rev-list", "--first-parent", "--ancestry-path",
                    ref + "..refs/b/main").split()
        main = set(git(folder, "rev-list", "--first-parent", "-20000", "refs/b/main").split())
        if git(folder, "rev-parse", ref).strip() not in main and chain:
            base, how = chain[-1] + "^1", "merge"
        else:
            how = "ff"
            base = git(folder, "rev-list", "-1", "--first-parent",
                       "--before=" + created.strftime("%Y-%m-%dT%H:%M:%SZ"), ref + "^").strip()
            base = base or ref + "^"
    return git(folder, "rev-list", "--reverse", "--topo-order", ref, "^" + base).split(), how


def one_repository(item):
    name, prs = item
    path = WORK / "out" / (name.replace("/", "__") + ".pkl")
    if path.exists():
        return name + ": done before"
    records, files = [], []
    try:
        folder = clone(name, list(prs.number))
    except Exception as e:
        pd.to_pickle((records, files), path)
        return f"{name}: not available ({str(e)[-80:]})"
    times = np.array([int(x) for x in git(folder, "log", "--first-parent", "--format=%ct",
                                          "refs/b/main").split()])
    for r in prs.itertuples():
        ref = f"refs/p/{r.number}"
        try:
            commits, how = own_commits(folder, ref, r.t0)
            merged = (r.t - pd.Timestamp(0)).total_seconds()
            records.append(dict(
                pr_id=r.pr_id, n_commits=len(commits), how=how,
                landed_within_s=np.abs(times - int(merged)).min(),
                has_merge_base=git(folder, "merge-base", ref, "refs/b/main",
                                   ok=False).returncode == 0))
            if commits and len(commits) <= 250:
                log = subprocess.run(
                    ["git", "-C", str(folder), "-c", "core.quotepath=off", "log",
                     "--no-walk=unsorted", "--stdin", "--format=%x01C %H", "-p", "--no-color",
                     "--no-ext-diff", "--no-textconv", "-M", "--root",
                     "--diff-merges=first-parent"],
                    input="\n".join(commits[:30]).encode(), env=ENV, capture_output=True,
                    timeout=600, check=True)
                files += [dict(pr_id=r.pr_id, **x)
                          for x in parse_log(log.stdout.decode(errors="replace"))]
        except Exception as e:
            print("  skipped", name, r.number, str(e)[-80:])
    pd.to_pickle((records, files), path)
    return f"{name}: {len(prs)} PRs"


if __name__ == "__main__":
    jobs = shared_window()
    print(jobs.groupby("cohort").y.agg(["size", "sum"]))
    assert (len(jobs), jobs.y.sum()) == (6075, 169)
    if os.environ.get("B1_ONLY"):                      # comma-separated repositories, for a trial
        jobs = jobs[jobs.repo.isin(os.environ["B1_ONLY"].split(","))]
    todo = list(jobs.groupby("repo"))
    with ThreadPoolExecutor(int(sys.argv[1]) if len(sys.argv) > 1 else 8) as pool:
        for message in pool.map(one_repository, todo):
            print(message, flush=True)
    parts = [pd.read_pickle(WORK / "out" / (n.replace("/", "__") + ".pkl")) for n, _ in todo]
    prs = jobs.merge(pd.DataFrame([r for p in parts for r in p[0]]), on="pr_id", how="left")
    # Quality filter: known merge base, at most 100 commits, merged close to the recorded time.
    prs["passes_filter"] = (prs.has_merge_base.eq(True) & (prs.n_commits <= 100)
                            & ((prs.how == "merge") | (prs.landed_within_s <= 60)))
    prs.to_pickle(DATA / "git_prs.pkl")
    pd.DataFrame([f for p in parts for f in p[1]]).to_pickle(DATA / "git_files.pkl")
    print(prs.groupby("cohort").passes_filter.agg(["size", "sum"]))
