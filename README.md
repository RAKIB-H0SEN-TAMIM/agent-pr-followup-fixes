# Replication package

**Does Reading the Code Help? Predicting Verified Follow-Up Fixes on Merged AI-Agent Pull Requests**

Rakib Hosen Tamim, ORCID [0009-0000-5840-5703](https://orcid.org/0009-0000-5840-5703)

Archived on Zenodo. Version 2.0.0, the one used in the manuscript:
[10.5281/zenodo.25572068](https://doi.org/10.5281/zenodo.25572068). All versions:
[10.5281/zenodo.25572067](https://doi.org/10.5281/zenodo.25572067).

The package rebuilds the data, runs every test in the paper, and checks the saved predictions
and tables against the printed numbers. It matches **version 2** of the manuscript.

## Quick check (about one minute)

```
pip install -r requirements.txt          # Python 3.13.18
cd scripts
python verify_outputs.py                 # planned and secondary results
python verify_added_checks.py            # six post hoc checks of Section 3.6
```

Main numbers of the post hoc checks, all in `expected/added_checks/`:

| Paper | Printed | File | Where |
|---|---|---|---|
| RQ1, Table 4 | planted signals, for example gain +0.043 at a target of 0.65 | `planted_signal_summary.csv` | one row per level; single draws in `controls_planted_*.csv` |
| RQ1 | noise control, mean gain +0.002 | `controls_noise_*.csv` | mean of `vs_meta` over 20 draws |
| RQ2 | each episode counted once, +0.003 [-0.010, 0.013] | `episode_weighted.csv` | `released`, `unseen`, `meta+unixcoder`, `vs_meta` |
| RQ2 | without Chronicle-Wire, -0.023 to +0.005 | `influence.csv` | `released`, `meta+unixcoder`, `repo_id` 29301872 |
| RQ4 | changed lines 0.657 [0.588, 0.721]; all metadata 0.534; 1.3% of pairs | `within_repository_followup.csv` | `released`, `min_prs` 2 |
| RQ4 | averaged over pairs: 0.582, 0.602, 0.590 | `within_repository.csv` | `released`, `unseen`, `score`, column `pooled_pairs` |
| RQ4 | recall 0.409 and its change -0.044 | `triage.csv` | `released`, `unseen`, `recall_top20_prs` |

## Full run

```
export B1_DATA=../data B1_RESULTS=../results
python 01_build_agent_data.py            # downloads about 0.6 GB
python 03_agent_analysis.py released
python 03_agent_analysis.py drop35
python 03_agent_analysis.py docs_to_negative
python 03_agent_analysis.py drop_chronicle_wire
python 04_extra_tests.py
python 07_human_vs_agent.py main
python 07_human_vs_agent.py filter_check
python 07_human_vs_agent.py filter_check_infold
python 08_error_analysis.py
python 09_share_check.py released
python 09_share_check.py drop35
python check_results.py                  # new results against expected/
python 10_added_checks.py                # post hoc checks, read the predictions of step 03
python 12_within_repository_followup.py
python 11_signal_controls.py noise 0 20
python 11_signal_controls.py planted 0 20
python verify_added_checks.py ../results
python 13_figures.py
```

The rules of the post hoc checks, with the time at which each part was written, are in
`ADDED_CHECKS_PLAN.md`.

Steps 02, 05 and 06 are optional, because their output is in `data/`.

| Part | Approximate time, two CPU cores, no GPU |
|---|---|
| All analysis steps (03, 04, 07, 08, 09) | 15 to 30 minutes |
| 10 and 12, post hoc checks without training | 3 minutes |
| 11, 20 draws of each control | 15 minutes |
| 02, embeddings of 16,606 chunks (agent PRs) | 40 minutes |
| 05, commits and diffs from about 630 GitHub repositories | 30 to 60 minutes, several GB of disk |
| 06, data set and embeddings of 12,114 chunks (human PRs) | 30 minutes |

If several scripts run at the same time, set `B1_THREADS=1`, `OMP_NUM_THREADS=1` and
`OPENBLAS_NUM_THREADS=1`. Otherwise they slow each other down severely.

## Scripts

| Script | What it does | Paper |
|---|---|---|
| `common.py` | Models, folds, seeds, bootstrap and verdict rules | Methods |
| `01_build_agent_data.py` | Downloads AIDev and the labels at pinned versions; builds the 4,505-PR frame, metadata, fix groups, revert-only flags and code text | Methods |
| `02_embed_unixcoder.py` | Frozen UniXcoder embeddings of agent PRs | Methods |
| `03_agent_analysis.py` | All splits, both fusion designs, intervals and verdicts, for one label definition | RQ1, RQ2, RQ3 |
| `04_extra_tests.py` | Metadata baselines, 50 SVD components, fix-type pipeline check | RQ1 |
| `05_fetch_human_prs.py` | Rebuilds the commits and diffs of human and agent PRs from GitHub | RQ5, Appendix C |
| `06_build_human_data.py` | Builds the agent-versus-human data set | RQ5, Appendix C |
| `07_human_vs_agent.py` | Agent-versus-human comparison and the filter check | RQ5, Appendix C |
| `08_error_analysis.py` | Errors when the top 20% are flagged, and largest rank changes | RQ4, Appendix D |
| `09_share_check.py` | Stability of the share of the drop that comes from shared fix PRs | RQ3 |
| `10_added_checks.py` | Post hoc: within-repository and episode-weighted ROC-AUC, influence, triage | RQ1, RQ2, RQ4 |
| `11_signal_controls.py` | Post hoc: noise control and planted signal (`noise 0 20`, `planted 0 20`) | RQ1 |
| `12_within_repository_followup.py` | Exploratory: simple rules, rank averages, minimum sizes, permutation test | RQ4 |
| `13_figures.py` | Figures 1 and 2 | RQ1, RQ4 |
| `verify_added_checks.py` | Saved post hoc tables against the numbers printed in version 2 | RQ1, RQ2, RQ4 |
| `verify_outputs.py` | Saved predictions and tables against `expected/paper_numbers.csv` | all |
| `check_results.py` | A new run (`results/`) against the saved tables (`expected/`) | all |

## Data and versions

| Source | Pinned version | Licence |
|---|---|---|
| AIDev, Hugging Face `hao-li/AIDev` | revision `68ed5f4b80d27a9e057fc57567f38bd322ac73ec` | CC BY 4.0 |
| Follow-up fix labels, GitHub `wannita901/pr-fix-authorship` | commit `c08d16b112eccd11cdbaa9fb9edcf8c43226deaa` | MIT |
| UniXcoder, Hugging Face `microsoft/unixcoder-base` | revision `5604afdc964f6c53782a6813140ade5216b99006` | see its model page |

- The commits and diffs of human PRs were collected from public GitHub repositories on
  **23 December 2026**. A new run of step 05 can differ, because repositories can be deleted,
  renamed or rewritten.
- The embeddings were computed on the same day on a CPU in `bfloat16`. They depend slightly on the
  processor and on how texts are batched, so use the shipped files to repeat the exact numbers.
- Use scikit-learn 1.9.1. Version 1.6.1 builds other grouped folds, which changes the results.

Shipped in `data/`:

- `agent_unixcoder.npz`: embeddings of the 4,505 agent PRs.
- `human_frame.csv`: identifiers, outcome and metadata of 2,012 agent and 3,215 human PRs.
- `human_term_counts.npz`: term counts of their code, without the terms or the source text.
- `human_unixcoder.npz`: their embeddings.

The package holds no source code of the studied repositories and no GitHub user profiles. Pull
requests are identified by repository and number, and a repository name includes its owner.

## Two notes on reading the tables

**1. Verdict columns.** The `verdict` column in `gains.csv` holds what the original scripts printed.
Their rule gives `NO LARGE GAIN` when the upper limit is below +0.05, without the condition that
the interval includes zero. The paper uses the rule of the first written plan, which has that
condition. The column `verdict_paper` holds that version. The two differ in four results that the
paper reports and marks with a dagger:

| Folder | Test | Model | `verdict` | Paper |
|---|---|---|---|---|
| `released` | `fix_group` | `meta+unixcoder` | NO LARGE GAIN | UNCERTAIN (dagger) |
| `released` | `fix_group` | `meta+tfidf` | NO LARGE GAIN | UNCERTAIN (dagger) |
| `released` | `unseen` | `fusion+tfidf` | NO LARGE GAIN | UNCERTAIN (dagger) |
| `drop_chronicle_wire` | `unseen` | `meta+unixcoder` | NO LARGE GAIN | UNCERTAIN (dagger) |

They also differ in two rows that the paper does not report: `released`, `time_strict`,
`fusion+unixcoder`, and `drop35`, `fix_group`, `meta+tfidf`. The primary verdict is the same under
both rules.

**2. TF-IDF in the filter check.** The filter check keeps the 1,371 agent PRs (47 positives) that
pass the filter for human PRs. In `human_filter_check/`, the TF-IDF vocabulary was built on all PRs
and not inside the training folds. These TF-IDF rows are therefore not reported in the paper. The
metadata and UniXcoder rows are not affected. `human_filter_check_infold/` repeats the check with
the vocabulary chosen inside the training folds.

## Licence

The code is under the MIT licence (`LICENSE`). The files in `data/` and `expected/` are under
CC BY 4.0, with credit to the sources they are derived from (`LICENSE-DATA.md`).
