# How much can within-lot review recover?

A lot can contain multiple classification errors. Can a reviewer find enough
of them to justify spending part of a fixed review budget on random probes?

## Historical diagnostic

We audited the indices, labels and scores of five lot-disjoint CE models and
five seeds on the official split. The former have 16–42 distinct raw maps
shared between training and test per fold, even though the lots are disjoint.
We connected lots sharing an identical original map and set aside 25,587 of
169,778 labelled wafers by component before this analysis. Historical models
may have trained on some of these rows. These estimates are exploratory.

On 144,191 development wafers in 9,141 lots, the five out-of-fold predictions
contain 2,570 mistakes. A lot with e errors contributes e(e−1)/2 pairs.
The primary permutation moves errors within each fold, true class, maximum
softmax probability decile and die-count quartile. It preserves all stratum
error counts. We sum pairs across folds and use a one-sided plus-one p-value
with 9,999 draws. The primary strata allow 2,563 errors to move.

| Control | Observed pairs | Permutation mean | Ratio | p |
| --- | ---: | ---: | ---: | ---: |
| Fold only | 1,151 | 501.74 | 2.294 | 0.0001 |
| Primary | 1,151 | 892.91 | 1.289 | 0.0001 |
| Also condition on lot predicted pattern share | 1,151 | 1,074.16 | 1.072 | 0.0168 |
| Exclude maps seen in training or validation | 1,151 | 893.07 | 1.289 | 0.0001 |
| Remove the top contributing lot in each fold | 994 | 851.15 | 1.168 | 0.0005 |

Only the primary row is a planned primary test. The change with predicted
pattern share motivates testing lot context without spending labels. It does
not identify a causal effect.

## Decision under a review budget

For each fold of N wafers, spend B = floor(0.10 N) reviews and draw
m = floor(B/5) random probes without replacement. In a lot with e errors,
the expected number of unprobed errors with another error probed is

```text
e × [(N − m)/N − choose(N − e, m)/choose(N, m)].
```

This grants perfect knowledge of every remaining error in triggered lots
and ignores second-round capacity. It bounds expected extra reach for this
trigger rule only. At a 10% total budget this gives 3.06 errors per 10,000
inputs, below the prespecified practical threshold of 20. At 5% it gives 1.56.
We stop the random first-error expansion experiment.

| Single-pass priority | Errors left at 5% review | Errors left at 10% review |
| --- | ---: | ---: |
| Lowest maximum probability | 486 | 109 |
| Smallest top-two margin | 490 | 110 |
| Highest entropy | 479 | 109 |

Each reviewed prediction is assumed to be corrected perfectly. Confidence
ranking leaves only 7.56 errors per 10,000 inputs at 10%, so even a perfect
replacement could not clear the same threshold here. We keep the original
threshold and report this limitation.

On the official split, applying the historical 1% empirical thresholds to
98,150 target rows outside the holdout yields 9.89%–20.02% error among accepted
predictions across five seeds. Most errors assign a pattern to a wafer labelled
`none`. The seeds share the same target rows. Training size and population
also differ across split schemes. The next comparison should track both error
directions under a fixed budget. The label `none` describes annotation status
for the eight patterns and does not establish electrical quality.

## Reproduce on Myriad

Use a separate source snapshot. The audit reads the existing processed data,
canonical maps, historical split files, model outputs and uncertainty JSON
from the original project. All new outputs go under the snapshot's runs directory.
Wait for each producer to finish successfully before using its job ID.

```bash
mkdir -p logs runs
job=jobs/myriad/review_preflight.sh
sbatch "$job" audit
audit="$PWD/runs/audit_<audit-job-id>"
sbatch "$job" diagnostic "$audit" 199
sbatch "$job" diagnostic "$audit" 9999
sbatch "$job" transfer "$audit"
sbatch "$job" prepare "$audit"
sbatch "$job" check
sbatch "$job" regression
folds="$PWD/runs/folds_<prepare-job-id>"
sbatch --array=0 jobs/myriad/train_review_fold.sh "$folds"
```

The new training file excludes the held-out rows entirely. Stratified group
folds use map-linked components, including for the inner validation pool.
A fixed random split of those components reserves half of the validation
groups for calibration. Only development predictions drive early stopping
and temperature fitting. Bootstrap intervals resample components.

Inspect the class counts in `manifest.json` and the first fold's
`verified.json` before scheduling the other folds. Verification checks the
data hashes, split membership, row ordering, labels and finite scores.
The rarest calibration subset contains only two Near-full examples in one
fold. Per-class conclusions need explicit denominators. No production risk
guarantee follows from this protocol.
