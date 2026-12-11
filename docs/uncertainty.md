# Post-hoc uncertainty (M2)

`reliable_adc.uncertainty` works on arrays of logits or probabilities, so it runs on
the `logits.npz` files that M1 training saved. Calibration data is always the
validation slice (lots disjoint from training); evaluation is the test slice.

| Module | What it does | Key output |
|---|---|---|
| `calibration` | Temperature scaling: one `T` fitted by NLL on validation logits | calibrated probabilities, same argmax |
| `selective` | Accept a prediction when its confidence clears a threshold | risk–coverage curve, AURC, threshold for a target error rate |
| `conformal` | Split conformal sets with LAC or APS scores, marginal or per class | coverage, mean set size, per-class coverage |
| `routing` | Auto / assist / manual from conformal set size | route shares, auto purity |
| `shift` | Detect a shift from outputs (BBSD); recalibrate on a few labelled wafers of the new data | detection rate by batch size; guarantees vs labels spent |
| `labelshift` | Estimate the new class mix from unlabelled outputs (EM, BBSE); reweight probabilities, risk thresholds and conformal sets | prior error, adapted metrics |

## Fab vocabulary

- **Coverage** = share classified automatically = 1 − rejection rate (拒判率).
- **Selective risk** = error rate among the automatically classified = 1 − purity (纯度).
- A threshold is chosen on validation for a target risk (for example 1%), then
  checked on test: under shift the realised risk can exceed the target, and
  measuring by how much is the point.

## Guarantees and what breaks them

- `threshold_for_risk(..., delta=0.05)` scans thresholds from the strictest down
  and keeps going only while a Clopper–Pearson bound stays within the target
  (fixed-sequence testing, as in Learn-then-Test). With i.i.d. data, the chosen
  threshold has true risk above the target with probability at most 5%, search
  included. Without `delta` the rule is the plain empirical one, with no guarantee.
- Conformal sets cover the true class with probability ≥ 1 − α on average over
  calibration draws when calibration and test data are exchangeable. The
  class-conditional variant gives that per class. Lot shift and the S3 split
  break exchangeability; M2 reports how far coverage falls.
- APS is randomised by default (Romano et al.). The deterministic variant drops very
  confident true classes from their own sets; on the lot split it covered Edge-Ring
  only 27–41% of the time.

## Running it

```bash
python scripts/evaluate_uncertainty.py runs/cnn --out runs/uncertainty
```

Per run, the script splits the validation slice into two random halves (seed 0). It
fits `T` on the first half. On the second half, with `T` fixed, it chooses the
selective thresholds and calibrates the conformal sets, so those calibration scores
stay exchangeable with test scores. It then reports, on test:

- ECE and NLL before and after scaling;
- AURC;
- coverage and realised risk at target risks of 0.5%, 1%, 2% and 5%, with
  thresholds chosen on validation, both empirical and bound-based;
- conformal coverage, set size and worst-class coverage for α ∈ {0.01, 0.05, 0.1},
  LAC/APS, marginal and per class;
- three-way routing from LAC sets at α = 0.01 (summary) and at every α (JSON):
  - **auto**: the set has one class;
  - **assist**: the set has 2–3 classes;
  - **manual**: the set is empty or larger.

  It reports the share of each route and the purity of the auto route.

## Label shift (the official split)

The first M2 run showed every guarantee failing on S3: a 1% risk target gave 13–20%
realised risk, and 90% LAC sets covered 33–39%. S3 is mainly a label shift. In
official training, `none` is 68% and Edge-Ring 16%; in official test they are 93%
and under 1%. The evaluation therefore adds three versions of the class prior for
the new data:

- `em`: Saerens et al. EM on the test outputs (no labels);
- `bbse`: black-box shift estimation from the confusion matrix on the
  temperature-fit half;
- `oracle`: the true test prior, as an upper bound.

With `w = π_test / π_source`, it reweights probabilities and the calibration half,
then reports:

- accuracy, macro-F1 and ECE;
- importance-weighted risk thresholds;
- label-shift conformal sets (Podkopaev and Ramdas, 2021);
- routing.

Under S1/S2 the estimated prior should barely move, which makes those splits the
sanity check.

### Result: S3 is not only label shift

On S3, estimating the prior without labels made things worse. EM put Edge-Loc at
24–33% when the truth is 2.4%, pulled there by the model's own `none` → Edge-Loc
errors, and CE accuracy fell from 0.79 to 0.65. Even the true prior left a 1% risk
target at 8.5–14% realised risk. The look of each class changes too (`p(x | y)`),
so unlabelled reweighting cannot restore the guarantees. On S2, all three priors
are within 0.01 L1 of the truth and change nothing, as expected.

## Shift detection and few-label recalibration

- **Detection** (`detect_n{25,100,500}`): the share of random test batches of that
  size that BBSD flags at level 0.05, against the calibration half. On S1/S2 this
  is the false-alarm rate. On S3 it is the power: how small a batch is enough to
  notice the shift from outputs alone.
- **Few-label recalibration** (`fl{m}_*`): draw `m` ∈ {100, 300, 1000, 3000} random
  test wafers as if reviewed, and refit the 1% risk threshold (empirical and
  bound-based) and LAC sets on them only. Evaluate on the rest, over 100 draws.
  The mean coverage at the bound-based threshold is the automation rate that `m`
  labels buy with the guarantee back. The 90th-percentile realised risk shows
  the bad draws.

### Result (round 3) and what changed for round 4

Detection is immediate on S3 (every batch of 25 flagged). A few hundred random
labels restore LAC coverage and 99% auto purity, but the bound-based threshold
accepts nothing below about 1,200 labels. That is a property of its default start:
the fixed-sequence scan begins at the size where an error-free set has a bound of a
quarter of the target, ⌈log δ / log(1 − target/4)⌉ ≈ 1,197 at 1% and δ = 0.05.
Round 4 adds:

- **`bound_half_*`:** the same test started at half the target (≈ 598 wafers). Any
  fixed start is valid; an earlier start needs fewer labels, but its first test
  fails on fewer errors.
- **`fll{m}_*`:** whole lots are labelled, as a fab reviews them, until at least `m`
  wafers are labelled. Evaluation uses the other lots only. This needs the lot ids,
  which come from the processed arrays named in the run's config. Wafers in a lot
  are alike, so `m` lot-sampled labels are worth fewer than `m` random ones. Only
  the empirical threshold, conformal sets and routing are refitted, and coverage and
  violation rates are measured on held-out lots. The Clopper-Pearson bound treats
  wafers as independent trials. When whole lots are labelled, a few lots that are
  entirely wrong are missed by most draws, so a bound that counts wafers would not
  hold (Codex review on PR 17). A lot-level bound would need many more lots than
  these label budgets give.
- **Repeats:** 100 draws instead of 20, so violation rates near δ = 5% are
  readable.
- **Ensembles:** five-seed deep ensembles (decision M2-5) appear as their own
  summary sections.

