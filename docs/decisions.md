# Decision log

Short records of choices that change results, with the alternative that was
rejected and why. New entries go at the bottom.

## M1-1 Canonical cache instead of reading the pickle everywhere

**Decision:** convert `LSWMD.pkl` once into a pandas-free `.npz`.
**Alternative:** read the pickle in every script.
**Why:** the pickle only loads with some pandas versions; tying every experiment to
one pandas version would make the cluster environment fragile. The cache also
loads faster.

## M1-2 Duplicate policy

**Decision:** drop conflicting-label groups; drop test copies of cross-split
duplicates; keep same-split duplicates.
**Alternative:** drop every duplicate.
**Why:** identical defect-free maps of one product are real, distinct wafers.
Removing them would shrink `none` for no reason. Only duplicates that leak across
the official split or carry contradictory labels bias the evaluation.

## M1-3 Keep two resize strategies

**Decision:** produce both `stretch` and `pad` at 64x64 and ablate on S2.
**Alternative:** pick one.
**Why:** stretching changes the shape of Scratch and Loc patterns on non-square
layouts; padding wastes resolution. Which matters more is an empirical question,
and both are cheap.

## M1-4 Lot-level bootstrap for confidence intervals

**Decision:** resample lots, not wafers.
**Alternative:** wafer-level bootstrap.
**Why:** wafers in a lot are correlated, so wafer-level intervals are too narrow.
A unit test shows the difference on synthetic data with lot effects.

## M1-5 Validation sets follow the split scheme

**Decision:** in S2/S3 the validation slice is carved by lot from the training
lots.
**Alternative:** a random validation slice.
**Why:** early stopping and model selection on wafers whose sister wafers are in the
training set would pick models that are good at recognising lots. That is the
leakage S2/S3 exist to remove.

## M1-6 No resampling for class imbalance

**Decision:** handle imbalance through the loss (weighted CE, focal,
logit-adjusted), not by oversampling.
**Alternative:** class-balanced sampling.
**Why:** M2 needs predicted probabilities that mean something. Oversampling shifts
the implied class prior, so every model would need prior correction before
calibration could be compared. Logit adjustment changes only the training
objective; at test time the logits are used as is.

## M1-7 D4 augmentation only

**Decision:** rotations by 90 degrees and flips; no translation, crop or scale.
**Why:** Edge-Loc and Loc differ only in distance from the centre. Any transform
that moves dies radially can turn one class into the other.

## M1-8 Single-GPU, resumable jobs

**Decision:** every run is one GPU; it checkpoints each epoch and skips itself
when finished.
**Why:** single-GPU jobs can start on any free Myriad GPU node, while 4-GPU jobs
wait for a whole node. Resumable runs make pre-emption and time limits harmless:
resubmitting the same array is always safe.

## M2-1 The official split is the shift setting; the lot split is the control

**Decision:** M2 measures calibration, selective prediction and conformal coverage
under S3 (official), and uses S2 (lot) as the no-shift reference. Calibration data
is always the validation slice of the training lots.
**Alternative:** the original plan, with S2 as the main shift setting.
**Why:** M1 showed S2 costs at most 0.02 macro-F1 versus S1, while S3 costs
0.21–0.32 and raises the CE model's ECE from about 0.005 to 0.10. Lot shift in the
S2 sense is too small to stress the methods; S3 is a real distribution change.

## M2-2 Post-hoc methods first, on saved logits

**Decision:** temperature scaling, confidence thresholds and split conformal sets
run on the logits saved by M1 training, on CPU.
**Why:** they need no retraining, so every M1 run can be evaluated at once and
the comparison across losses is free. Methods that need new training (deep
ensembles, MC dropout, Laplace) come after, and are judged against this baseline.

## M2-3 Treat the official split as label shift first

**Decision:** adapt to S3 by estimating the test class prior from unlabelled
outputs (EM, BBSE) and reweighting, before trying lot-grouped calibration.
**Alternative:** lot-grouped conformal calibration, as first planned.
**Why:** S2 showed that new lots alone do not break calibration. The S3 failure
lines up with its class mix: `none` goes from 68% to 93%, Edge-Ring from 16% to
under 1%, and the CE model's main S3 error is `none` read as Edge-Loc. A prior
estimate needs only the model's outputs on a new batch, which a fab has without
waiting for review labels.

## M2-4 After a shift: detect from outputs, recalibrate with a few labels

**Decision:** report how quickly a shift is detected from model outputs (BBSD), and
how many reviewed wafers of the new data restore the 1% risk guarantee.
**Alternative:** keep looking for an unlabelled correction.
**Why:** M2-3 showed S3 changes `p(x | y)`, not only the class mix. Even the true
prior leaves 8.5–14% risk at a 1% target, and estimated priors make it worse.
A fab already reviews some wafers. The useful questions are when to raise an alarm
and how many reviews to spend, which turns the method into an operating cost.

## M2-5 Deep ensembles of five seeds, built from saved logits

**Decision:** train seeds 1-4 for the official-split runs (CE, weighted CE, focal)
and for the lot fold-0 CE control; combine them with M1's seed 0 by averaging
softmax outputs, and store the result as one more run's `logits.npz`.

**Why:** round 3 showed that few-label recalibration restores the guarantees but
leaves about 60% of official-split wafers for people. That share is set by how well
the model ranks its own errors, which post-hoc methods cannot change. Ensembles are
the strongest standard fix for confidence under shift (Ovadia et al., 2019) and
need nothing new in training. Storing them as logits keeps every post-hoc method
unchanged. MC dropout is left out: the ResNet-18 here has no dropout, so it would
need new training runs of a different model.

**Check:** the ensemble's few-label auto share on the official split, against the
single models' 38-42% at 1,000 labels.

## A+-1 Crop the border before any model sees an image

**Decision:** remove 4 px from every side of every Carinthia image.
**Alternative:** use the images as published.
**Why:** the published description says classes 1-5 carry a 3 px black strip on the
right edge and class 6 a 2 px strip. Any model can learn "class 6" from the strip.
The prepare script quantifies the leak (AUC of a border-only classifier) before and
after the crop, so the fix is shown, not assumed.

## A+-2 Classes 2 and 5 are novel defects, not classes

**Decision:** train and evaluate the classifier on classes 1, 3, 4, 6; keep the 8
class-2 and 4 class-5 images out of training and in every test fold as novel inputs.
**Alternative:** few-shot classification of all six classes (the original plan:
5/10/20 shots per class).
**Why:** with 4 images, class 5 cannot supply 5 shots plus any test images, and an
8-image class gives a recall estimate with a ±35 point interval. A new, rare failure
mode is also exactly what a fab needs flagged rather than classified, which makes
them a natural test of the M2 routing layer. Few-shot curves are still run on the
four closed classes.

## A+-3 Near-duplicate groups stand in for wafer ids

**Decision:** group images whose 256-bit dHash differ by at most 8 bits (transitively)
and keep each group on one side of every split.
**Alternative:** plain stratified k-fold.
**Why:** Carinthia publishes no wafer, lot or tool ids. Re-imaged sites or
neighbouring defects can look almost the same, which would leak through a random
split the way sister wafers leaked through S1 in M1. The report gives how many groups
were found; if there are none, the split reduces to stratified k-fold and says so.
