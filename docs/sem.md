# A+ part 2: SEM defect review images (Carinthia)

After optical inspection flags a site, a review SEM takes a high-magnification
image and the defect is classified (image-level ADC). Part 2 does that task on
public data and puts the reliability layer from M2 on top of it.

## Data

- [Carinthia](https://doi.org/10.5281/zenodo.10715190) (Infineon and KAI, 2024,
  CC BY 4.0): 4,591 SEM images of defects on one layer of unpatterned wafers,
  480x480 grayscale, six classes published only as numbers 1-6.
- [Carinthia-S](https://doi.org/10.5281/zenodo.16895427) (KAI and University of
  Sarajevo, 2025, CC BY 4.0): the same images (byte-identical, same labels) with
  expert-validated binary segmentation masks.

| class | 1 | 2 | 3 | 4 | 5 | 6 |
|---|---|---|---|---|---|---|
| images | 55 | 8 | 4,008 | 289 | 4 | 227 |

Class 6 means "no defect visible": the SEM was misaligned and imaged the area next
to the defect, so its masks are empty. That is itself an operational class: such
images should go back for re-imaging, not be classified.

## Data problems found and how they are handled

| problem | evidence | handling |
|---|---|---|
| Border shortcut | the dataset description says classes 1-5 have a 3 px black strip on the right, class 6 a 2 px strip | 4 px cropped from every side before anything else; `prepare_carinthia.py` reports the cross-validated AUC of "class 6 vs rest" from edge-strip statistics alone, before and after the crop, and `scripts/audit_border.py` adds a content-only control (see below) |
| Dirty masks | 395 masks have intermediate grey values; 2 are RGB and 2 RGBA | read as grayscale, thresholded at 127 |
| No split, no wafer or lot ids | neither dataset defines one | stratified grouped 5-fold, groups = near-duplicate clusters (dHash, Hamming ≤ 8 of 256 bits, transitive) so re-imaged sites never straddle train and test |
| Classes 2 and 5 have 8 and 4 images | class counts | not trained on; kept as "rare/novel defects" in every test fold (decision A+-2) |

### Border audit with a control

On the real data the edge-strip classifier separated class 6 at AUC 0.996 before the
crop and still 0.985 after it. Edge statistics also carry image content (class 6
images show bare substrate, which is brighter or darker everywhere), so that number
alone cannot say whether the artefact survived. `scripts/audit_border.py` therefore
reports the same classifier on interior strips of the same width (a content-only
control), the share of near-black pixels in the outer 3 right-hand columns per class
raw and cropped, and how well that share alone separates class 6. The crop removes
the artefact if the black share drops to about zero for every class and the cropped
edge AUC is no higher than the interior control.

## Splits

Closed set: classes 1, 3, 4, 6 (mapped to 0-3). For each of 5 outer folds, a
validation slice (about 15%, by group) is carved from the training part for early
stopping, calibration and conformal thresholds. All 12 rare-class images are added
to every test fold as novel inputs.

Class 3 is 87% of the data, so accuracy is meaningless: macro-F1, balanced accuracy
and per-class recall are reported, with per-fold spread.

```bash
python scripts/prepare_carinthia.py --data data/raw/carinthia_s/data --out data/processed --size 256
```

## Classical baseline

`sem/classical.py`, run by `scripts/run_sem_classical.py`:

1. non-local means denoising (keeps edges, unlike a Gaussian);
2. background flattening: subtract a σ = 25 px Gaussian blur, so charging and
   brightness gradients do not move the threshold;
3. Otsu on the absolute residual (defects can be brighter or darker than the
   substrate), opening and closing, then the connected component nearest the centre
   (review images are centred on the defect);
4. 39 features: region shape (area, perimeter, eccentricity, solidity, extent, axes,
   orientation, distance from centre, Hu moments), region contrast, and whole-image
   texture (GLCM contrast/homogeneity/energy/correlation, a 10-bin uniform LBP
   histogram, intensity percentiles);
5. LightGBM with balanced class weights, early-stopped on the validation slice.

The step 3 mask is also the threshold-segmentation baseline for the U-Net (Dice and
IoU against Carinthia-S masks; for class 6, the share of images where it correctly
finds nothing). Each fold saves log-probabilities for val, test and the novel images
in the `logits.npz` layout of the CNN runs (plus `novel_*` keys). The M2 functions
(temperature scaling, selective prediction, conformal sets) work on these arrays
directly; the wafer-map driver `evaluate_uncertainty.py` does not, because it reads
lot ids, so the SEM reliability layer gets its own driver script.

## Deep models

`sem/train.py`, run by `scripts/train_sem.py` with `configs/sem/base.yaml`:

| model | pre-training | what it tests |
|---|---|---|
| DINOv2 ViT-S/14 | self-supervised, 142M natural images | the main model; do generic foundation features transfer to SEM? |
| ResNet-50 | ImageNet, supervised | the conventional transfer baseline |
| ResNet-18 | none (from scratch) | what pre-training buys on 3,600 training images |

Grayscale images are replicated to three channels, resized to 224 px and normalised
with ImageNet statistics. Fine-tuning uses AdamW, a 10x lower learning rate for the
pre-trained backbone than for the new head, cosine decay with warm-up, square-root
inverse-frequency class weights (class 3 is 87% of the data), and early stopping on
validation macro-F1. Augmentation: all 8 rotations and flips (review images have
no preferred orientation), brightness and contrast jitter, Gaussian noise.

Each run saves validation, test and novel logits, penultimate embeddings (for
Mahalanobis and kNN novelty scores), and test logits under imaging shifts.

### Imaging shift

`sem/corruptions.py` applies what a different tool or recipe changes, at three
severities and identically for every model: sensor noise (σ 6/12/24 grey levels),
lower contrast (×0.75/0.55/0.35), defocus blur (σ 1/2/3 px) and a charging-like
brightness ramp (±15/35/60 at the edges). The point is not robustness for its own
sake but whether calibration and the routing guarantees from M2 survive the shift.

### Few-shot

Two views of label efficiency on the four closed classes:

- **Frozen probes** (`scripts/extract_sem_features.py`, `scripts/run_fewshot.py`):
  DINOv2 and ResNet-50 embeddings, L2-normalised; cosine kNN and balanced logistic
  regression with 1, 2, 5, 10, 20, 50 shots per class (20 random draws each) and all
  training images.
- **Fine-tuning** DINOv2 on 5, 10 and 20 shots per class.

The reference point is IBM's report that a fine-tuned ViT reached over 90% accuracy
with 5-15 images per class on their own SEM data
([arXiv:2506.03345](https://arxiv.org/abs/2506.03345)); different data, so the numbers
are not directly comparable.

## Segmentation

`sem/unet.py`: a U-Net whose encoder is an ImageNet ResNet-34, with transposed-
convolution upsampling and skip connections at every scale; one logit per pixel.
Trained on each fold's training images (class 6 included, with empty masks, so the
model learns to predict nothing when no defect is visible) with BCE plus a batch
soft-Dice term: defects cover a median 2-8% of the image, and BCE alone would be
dominated by background. Augmentation applies the same rotation/flip to image and
mask. Early stopping on validation Dice.

Reported on the closed-set test images, against the classical threshold mask from
the baseline: Dice and IoU on images that contain a defect (overall and per class),
and on class 6 the share of images where the prediction is correctly empty.

## Reliability layer

`sem/reliability.py`, run by `scripts/evaluate_sem_reliability.py` over every run
under `runs/sem` (classical folds, deep runs, and seed ensembles built from runs that
differ only in their seed). It reuses the M2 functions unchanged on saved outputs:

1. the validation slice is split into stratified halves: one fits a temperature, the
   other sets selective thresholds and conformal quantiles with that temperature;
2. closed-set test: macro-F1, ECE before and after temperature scaling, realised
   risk and coverage at 1%, 2% and 5% target error, LAC conformal coverage and set
   size at 90% and 95%, and the auto / assist / manual routing from M2;
3. novel defects (classes 2 and 5, never trained on): the share that the 1% rule or
   a singleton conformal set would auto-classify (each is an error by definition),
   and AUROC against closed-set test images for four novelty scores: maximum
   softmax probability, energy, Mahalanobis distance with a tied covariance on the
   embeddings, and cosine distance to the 10th nearest training embedding. Energy
   needs raw logits, so it is not reported for the classical baseline or ensembles,
   whose outputs are log-probabilities. For an ensemble, each member's embedding
   scores are computed in its own space and averaged;
4. imaging shift: macro-F1, ECE, and the realised risk of the 1% threshold chosen on
   clean data, on each corrupted copy of the test set.

### Novelty-gated routing

The first reliability run showed that confidence does not stop unseen defect types.
At the 1% target, 73-100% of the 12 rare-class images were auto-classified, while
Mahalanobis and kNN separated them at AUROC 0.98-0.99. `sem/novelty.py` therefore
puts a feature-space gate in front of the confidence threshold:

1. a kNN or Mahalanobis score is computed for every image, and the gate's cut-off
   is set so that a chosen share (`keep`, 95% or 99%) of closed-set validation
   images pass. The scores come from the threshold half of the validation slice;
2. the confidence threshold for the risk target is chosen on the validation images
   that pass the gate;
3. an image is auto-classified only when it passes both, and everything else goes
   to review.

For runs whose `features.npz` holds validation embeddings,
`evaluate_sem_reliability.py` reports the auto share, realised risk and novel leak
(the share of novel images auto-classified) for confidence only, the kNN gate and
the Mahalanobis gate.

### Leave-one-class-out

Twelve rare images give wide error bars. `scripts/run_sem_loco.py` (job
`sem_loco.sh`, CPU) repeats the novelty test with each closed class held out in turn,
on the frozen DINOv2 and ResNet-50 embeddings: a balanced logistic-regression probe
is trained on the other three classes of a fold, and every image of the held-out
class is a novel query. None of those images is ever seen in training, so all of
them can be used. The novel pool then holds 55 to 4,008 images instead of 12.
Holding out class 3 leaves a training set of about 400 images from the three small
classes: this is the hardest case, not a typical one.

### Shift detection and recalibration

Thresholds chosen on clean data break under heavy imaging shift: in the first run,
single models realised 2.9-5% risk at the 1% target under blur, charging and noise
at severity 3. `sem/shift_response.py` applies the two responses that M2 tested on
wafer maps, for every corrupted copy of the test set:

- **detect**: BBSD (a KS test per softmax dimension with a Bonferroni correction)
  between clean validation probabilities and random batches of 10, 25 or 50 new
  images. The share of flagged batches is the detection power; on clean test
  images it is the false-alarm rate;
- **recalibrate**: refit the 1% threshold and the LAC 90% quantile on 50, 100 or
  200 reviewed shifted images (20 random draws), and report realised risk (mean and
  90th percentile) and coverage on the rest.

Both appear as tables in `runs/sem_reliability/summary.md`.

## Ablations: what each safeguard is worth

The main results use two safeguards and three training choices. Round 2 measures
each one by changing it alone, on DINOv2 ViT-S, seed 0, all five folds
(`manifests/a2_ablation.txt`, 20 GPU tasks):

| condition | what changes | cache |
|---|---|---|
| `random_split` | folds ignore the near-duplicate groups | `ablation_random` (`--split random`) |
| `no_crop` | the 2-3 px border strip that leaks class 6 is kept | `ablation_nocrop` (`--crop 0`) |
| `ce_loss` | plain cross-entropy instead of class-weighted | main |
| `no_augment` | no D4, jitter or noise augmentation | main |

All the caches hold the same images in the same order (one fingerprint), so the
runs can be compared image by image. `scripts/analyse_sem_ablation.py` pools each
condition's test predictions over folds and reports macro-F1 and class-6 recall with
95% bootstrap intervals. Where the test images match the reference, as for every
condition except `random_split`, it also reports the paired bootstrap difference to
the main runs. It also marks test images that have a near-duplicate twin among their
run's training images, and reports accuracy with and without a twin: under a random
split, this gap is the leak. ResNet-50 and the scratch ResNet-18 are compared against
the main runs in the same table, which puts a confidence interval on the model
ranking.

Near-duplicate groups are always computed on the standard 4 px crop, so `no_crop`
keeps the main groups and folds and changes only the pixels the model sees. The
prepare script stores the dHash bits, and `scripts/dup_radius_sweep.py` regroups
those exact bits at radii 0 to 12 (radius 8 reproduces the main groups). For each radius it reports the largest group and that
group's diameter in bits: a diameter well above the radius means the group is a
chain, not a cluster. This tests whether the 206-image group at radius 8 is
over-merged.
