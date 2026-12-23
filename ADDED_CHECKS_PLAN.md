# Rules for the added checks

Written 2026-12-23 14:10 UTC, before any result below was computed, and after all results of the
paper's first complete draft were known. All of these checks are therefore POST HOC.
None changes the primary contrast or its verdict. All results are reported, whatever they show.

1. Within-repository ranking. For each repository with both outcomes, ROC-AUC inside the
   repository; the mean over repositories is the main summary (a maintainer ranks PRs of one
   project). Secondary: all positive-negative pairs from the same repository pooled.
2. Episode-weighted ROC-AUC. Each positive gets weight 1 / (positives in its fix episode), so each
   of the 117 episodes counts once. Evaluation only, no retraining.
3. Influence. Each repository with a positive is left out of the evaluation in turn, and the change
   in the gain is recorded. No retraining.
4. Triage metrics. Recall when the top 20% of PRs are flagged, and recall when PRs are inspected in
   score order until 20% of all changed lines have been read.
5. Noise control. The rows of the UniXcoder embedding matrix are permuted across PRs (20 draws) and
   the full single-score design is rerun in unseen repositories. The mean gain is the cost of adding
   a code score that carries no signal.
6. Planted signal. A synthetic score with a known ROC-AUC (0.50, 0.55, 0.60, 0.65, 0.70, 0.75) and the
   same repository clustering as the real UniXcoder score replaces the code score; 20 draws per level.
   We record the gain, the interval and the verdict. This shows what the design can detect.

Intervals: 97.5%, the same repository bootstrap (1,000 samples) as in the paper. The verdict rule of
the first plan is applied to 1 and 2 for description only.

## Follow-up to item 1, exploratory

Written 2026-12-23 14:13 UTC, AFTER item 1 had shown that inside repositories the code-only scores rank PRs above
chance and all metadata does not. These steps try to break that observation; they are exploratory.

1a. Contrasts: code only minus all metadata, and code only minus size + effort.
1b. Only repositories with at least 10 PRs, and at least 20 PRs; all four label definitions.
1c. Simple rules inside repositories: lines changed, files, commits, not a documentation PR.
1d. A combination without fitted weights: inside each repository, the average of the percentile ranks of
    size + effort and UniXcoder, against size + effort alone. The same with TF-IDF.
1e. A permutation test: labels shuffled inside repositories (2,000 times), statistic = mean ROC-AUC.
1f. Added 14:14 UTC, after 1c showed that the line count was the best simple rule: the two code scores
    against the line count, and the rank average of line count and code against the line count alone.
