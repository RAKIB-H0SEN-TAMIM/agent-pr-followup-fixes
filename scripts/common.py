"""Shared settings, models, splits and bootstrap for the B1 replication package.

Folders (override with environment variables):
  B1_DATA     inputs and intermediate files   (default: ./data)
  B1_RESULTS  predictions and result tables   (default: ./results)
"""
import os
import warnings
from pathlib import Path

import lightgbm as lgb
import numpy as np
import pandas as pd
from sklearn.feature_extraction.text import CountVectorizer, TfidfTransformer
from sklearn.linear_model import LogisticRegression
from sklearn.metrics import average_precision_score, roc_auc_score
from sklearn.model_selection import StratifiedGroupKFold, StratifiedKFold
from sklearn.pipeline import make_pipeline
from sklearn.preprocessing import StandardScaler

warnings.filterwarnings("ignore")

DATA = Path(os.environ.get("B1_DATA", "data"))
RESULTS = Path(os.environ.get("B1_RESULTS", "results"))
DATA.mkdir(parents=True, exist_ok=True)
RESULTS.mkdir(parents=True, exist_ok=True)

# LightGBM threads per process. Set B1_THREADS=1 when several scripts run at the same time.
THREADS = int(os.environ.get("B1_THREADS", 0)) or None

AIDEV_REVISION = "68ed5f4b80d27a9e057fc57567f38bd322ac73ec"
LABEL_COMMIT = "c08d16b112eccd11cdbaa9fb9edcf8c43226deaa"
UNIXCODER_REVISION = "5604afdc964f6c53782a6813140ade5216b99006"

SIZE = ["n_added", "n_deleted", "n_files"]
EFFORT = SIZE + ["n_commits", "n_rev", "n_com", "n_inl", "review_hours"]
HISTORY = ["repo_prs_90d", "repo_fixes_90d", "file_prs_30d", "file_fixes_30d"]
NUMERIC = EFFORT + HISTORY
CODE = ["tfidf", "unixcoder"]
KEYS = (["meta", "effort"] + [f"{k}_only" for k in CODE]
        + [f"meta+{k}" for k in CODE] + [f"fusion+{k}" for k in CODE])
METRICS = {"AUC": roc_auc_score, "PR_AUC": average_precision_score}

# Files left out of the code text, and files ignored by the file-history features.
NOT_CODE = (r"(\.lock|lock\.json|lock\.yaml|go\.sum|changelog[^/]*|\.min\.js|\.min\.css"
            r"|\.map|\.snap|\.svg)$")
NOT_HISTORY = r"(\.lock|lock\.json|lock\.yaml|go\.sum|changelog[^/]*)$"


def changed_lines(diff):
    """Keep added and removed lines, without the +++ and --- file headers."""
    if not isinstance(diff, str):
        return ""
    return "\n".join(l for l in diff.split("\n")
                     if l[:1] in "+-" and l[:3] not in ("+++", "---"))


# ---------------------------------------------------------------- models
def booster(seed=0):
    return lgb.LGBMClassifier(
        n_estimators=150, learning_rate=0.03, num_leaves=7, min_child_samples=40,
        subsample=0.8, subsample_freq=1, colsample_bytree=0.8, reg_lambda=5,
        random_state=seed, verbose=-1, n_jobs=THREADS)


def count_terms(text):
    """Counts for every term. The vocabulary is chosen later, on training rows only."""
    return CountVectorizer(token_pattern=r"[A-Za-z_]{2,}").fit_transform(text).tocsr()


def choose_vocabulary(counts):
    """Terms in at least 5 training PRs, limited to the 20,000 most frequent."""
    keep = np.where(np.bincount(counts.indices, minlength=counts.shape[1]) >= 5)[0]
    total = np.asarray(counts.sum(0)).ravel()[keep]
    return np.sort(keep[np.argsort(-total, kind="stable")[:20000]])


def logit(p):
    p = np.clip(p, 1e-6, 1 - 1e-6)
    return np.log(p / (1 - p))


def folds(n, rows, y, groups, seed):
    if groups is None:
        return list(StratifiedKFold(n, shuffle=True, random_state=seed).split(rows, y[rows]))
    return list(StratifiedGroupKFold(n, shuffle=True, random_state=seed)
                .split(rows, y[rows], groups[rows]))


class Study:
    """Data and models of the agent PR analysis."""

    def __init__(self, metadata, effort, counts, embeddings, y, fixed_vocabulary=False):
        self.M, self.ME, self.counts, self.E, self.y = metadata, effort, counts, embeddings, y
        self.fusion_weights = []
        self.vocabulary = None
        if fixed_vocabulary:                 # like CountVectorizer(min_df=5, max_features=20000)
            common = np.where(np.bincount(counts.indices, minlength=counts.shape[1]) >= 5)[0]
            total = np.asarray(counts.sum(0)).ravel()[common]
            self.vocabulary = np.sort(common[(-total).argsort()[:20000]])

    def code_logit(self, kind, train, test, y=None):
        """Fit the code model on the training rows and return log-odds for the test rows."""
        y = self.y if y is None else y
        if kind == "tfidf":
            vocab = (choose_vocabulary(self.counts[train]) if self.vocabulary is None
                     else self.vocabulary)
            model = make_pipeline(TfidfTransformer(sublinear_tf=True),
                                  LogisticRegression(C=1, max_iter=2000))
            model.fit(self.counts[train][:, vocab], y[train])
            return model.decision_function(self.counts[test][:, vocab])
        model = make_pipeline(StandardScaler(), LogisticRegression(C=0.001, max_iter=2000))
        return model.fit(self.E[train], y[train]).decision_function(self.E[test])

    def fit_predict(self, train, test, groups, seed=0):
        M, y = self.M, self.y
        p_meta = booster(seed).fit(M[train], y[train]).predict_proba(M[test])[:, 1]
        out = {"meta": p_meta}
        if self.ME is not None:
            out["effort"] = (booster(seed).fit(self.ME[train], y[train])
                             .predict_proba(self.ME[test])[:, 1])
        inner = folds(3, train, y, groups, seed)
        if self.ME is not None:                       # needed for late fusion only
            oof_meta = np.zeros(len(train))
            for i, j in inner:
                oof_meta[j] = (booster(seed).fit(M[train[i]], y[train[i]])
                               .predict_proba(M[train[j]])[:, 1])
        for kind in CODE:
            oof_code = np.zeros(len(train))           # out-of-fold score for training PRs
            for i, j in inner:
                oof_code[j] = self.code_logit(kind, train[i], train[j])
            test_code = self.code_logit(kind, train, test)
            out[f"{kind}_only"] = 1 / (1 + np.exp(-test_code))
            out[f"meta+{kind}"] = (booster(seed).fit(np.c_[M[train], oof_code], y[train])
                                   .predict_proba(np.c_[M[test], test_code])[:, 1])
            if self.ME is not None:
                fusion = LogisticRegression(C=1e6, max_iter=2000)
                fusion.fit(np.c_[logit(oof_meta), oof_code], y[train])
                out[f"fusion+{kind}"] = (
                    fusion.predict_proba(np.c_[logit(p_meta), test_code])[:, 1])
                self.fusion_weights.append([kind, *fusion.coef_[0]])
        return out

    def cross_validate(self, rows, groups, repeats=10):
        """Five folds, repeated; the out-of-fold predictions are averaged."""
        out = None
        for seed in range(repeats):
            for a, b in folds(5, rows, self.y, groups, seed):
                pred = self.fit_predict(rows[a], rows[b], groups)
                if out is None:
                    out = {k: np.full(len(self.y), np.nan) for k in pred}
                    for k in out:
                        out[k][rows] = 0
                for k, p in pred.items():
                    out[k][rows[b]] += p / repeats
            print(f"  repeat {seed + 1}/{repeats}", flush=True)
        return out


def load_agent_data():
    df = pd.read_csv(DATA / "agent_metadata.csv", parse_dates=["t"])
    emb = np.load(DATA / "agent_unixcoder.npz")
    assert len(df) == 4505 and (emb["id"] == df["id"].values).all()
    counts = count_terms(pd.read_parquet(DATA / "agent_code_text.parquet")
                         .set_index("id")["text"].reindex(df["id"]).fillna(""))
    cats = [c for c in df.columns if c.startswith("cat") and c[3:].isdigit()]
    study = Study(df[NUMERIC + cats].values, df[EFFORT].values, counts,
                  emb["emb"].astype(float), df["y"].values)
    return df, cats, study


# ---------------------------------------------------------------- inference
def cluster_boots(rows, groups, y, n=1000):
    """Draw whole repositories with replacement (seed 0)."""
    rng, g = np.random.default_rng(0), groups[rows]
    members = [rows[g == r] for r in np.unique(g)]
    boots = (np.concatenate([members[i] for i in rng.integers(0, len(members), len(members))])
             for _ in range(n))
    return [b for b in boots if 0 < y[b].sum() < len(b)]


def ci(values, level=97.5):
    tail = (100 - level) / 2
    return tuple(np.percentile(values, [tail, 100 - tail]))


def verdict_script(lo, hi, lo_effort):
    """Rule printed by the original scripts: no condition that the interval includes zero."""
    if lo > 0 and lo_effort > 0:
        return "HELPS"
    return "NO LARGE GAIN" if hi < 0.05 else "UNCERTAIN"


def verdict_paper(lo, hi, lo_effort):
    """Rule of the first written plan, used in the paper."""
    if lo > 0 and lo_effort > 0:
        return "HELPS"
    if lo <= 0 <= hi and hi < 0.05:
        return "NO LARGE GAIN"
    return "UNCERTAIN (dagger)" if hi < 0.05 else "UNCERTAIN"
