# Check of the cleaned scripts, 23 December 2026

All analysis steps (01, 03, 04, 07, 08, 09) were run from start to end with the scripts of this
package and compared with the output of the original analysis code.

| Output | Largest difference |
|---|---|
| Metadata, outcome and row order (step 01) | 0 |
| Predictions of every main, label-variant and agent-versus-human test, filter check included | below 1e-8 |
| Scores, gains, intervals, split gaps and the `verdict` column | below 1e-15, verdicts identical |
| Metadata baselines | 0 |
| Fix-type check | below 1e-6 |
| 50 SVD components | 0.0023 (see below) |

- The 50-component test changes slightly with the number of threads of the linear algebra
  library. The new run gave a ROC-AUC of 0.6306 instead of 0.6295; the verdict is the same.
  `expected/extra_tests.csv` holds the values printed in the paper.
- Steps 05 and 06 were tested on five repositories (30 PRs in the final data). All metadata,
  filter decisions and term totals were identical to the shipped data. Embeddings differed by at
  most 0.10 per coordinate (average standard deviation 0.93), because they are computed in
  bfloat16 and depend on how texts are batched. Step 02 uses the same embedding function. It was
  not run again on all agent PRs.
- `verify_outputs.py` passed: 372 scores recomputed from predictions, 551 printed numbers and
  verdicts, and 10 counts. It does not cover three facts in the text: the five fix episodes of
  Chronicle-Wire, the share of PRs cut by the UniXcoder input limits, and the size of the training
  set in the simple time split (script 03 prints the last one).

# Check of the version 2 scripts, 23 December 2026

- Scripts 10 and 12 were rerun in an empty results folder. All six tables that they write were
  identical to the shipped files (largest difference 0).
- Script 11 was rerun for draws 0 and 1 of both controls: 12 planted-signal rows and 2 noise rows,
  identical to the shipped files, verdicts included. The other 18 draws were run once.
- `verify_added_checks.py` passed: 144 printed numbers of the post hoc checks. It covers Table 4,
  RQ2 (episodes, influence) and RQ4 (within repositories, triage).
- `verify_outputs.py` passed again for the planned and secondary results.
