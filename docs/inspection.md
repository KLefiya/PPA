# A+ part 1: reference-comparison inspection

Optical pattern inspection compares each image with a reference of the same layout:
an adjacent die (die-to-die) or the design database (die-to-database). Whatever
differs, beyond what alignment error and imaging noise explain, is a defect
candidate. This part builds that pipeline and measures how it degrades with
misalignment.

## Data: DeepPCB, not semiconductor

No public dataset has semiconductor reference/test image pairs, so the method is
developed on [DeepPCB](https://github.com/tangsanli5201/DeepPCB): 1,500 pairs of a
defect-free template and a test image of printed circuit boards, 640x640, with
boxes for six defect types (open, short, mousebite, spur, spurious copper,
pin-hole). The README restricts use to research. **These are circuit boards, not
wafers**; what transfers is the method (registration, tolerant comparison, nuisance
filtering), not the numbers.

## Why simulate misalignment

DeepPCB pairs are already registered and binarised, which makes comparison nearly
trivial. A real stage never returns to exactly the same position, and illumination
drifts between scans. `inspection/perturb.py` moves each test image by a sub-pixel
rigid transform and changes gain, offset, blur and noise:

| level | shift | rotation | gain | offset | noise σ | blur σ |
|---|---|---|---|---|---|---|
| none | 0 | 0 | 1 | 0 | 0 | 0 |
| mild | ±3 px | ±0.5° | ±10% | ±10 | 3 | 0.5 |
| strong | ±10 px | ±2° | ±25% | ±25 | 8 | 1.0 |

The true transform is kept, so registration error is measured exactly (mean
displacement in pixels over a grid of image points).

## Pipeline

1. **Registration** (`inspection/register.py`): none; phase correlation
   (translation only); or ECC (rigid, invariant to gain and offset) started from
   phase correlation. Circuit layouts repeat, so the phase-correlation surface has
   near-equal peaks one trace pitch apart; an unconstrained argmax jumped a whole
   pitch on some strongly misaligned pairs (registration error about 200 px in a
   5-pair smoke test). The peak is searched only within 16 px, the stage's assumed
   positioning accuracy, on Hann-windowed images, then refined on a 1/20 px grid by a
   local upsampled DFT. An ECC result that moves more than 16 px from its start is
   rejected as divergence.
2. **Normalisation**: Gaussian denoising, then Otsu binarisation of each image.
3. **Tolerant comparison** (`inspection/detect.py`): extra material counts only where
   the reference has no copper within `tolerance` px; missing material only where the
   reference is copper on the whole neighbourhood. Edges that moved by less than the
   tolerance do not fire.
4. **Nuisance filtering**: morphological opening and closing, then connected
   components with area below `min_area` dropped. Each candidate keeps its polarity
   (extra or missing), which already separates spur/short/copper from
   open/mousebite/pin-hole.

## Evaluation

Detections and ground truth within 24 px of the border are ignored at every level,
so all settings are scored on the same region. Two matching rules:

- **IoU > 0.33** (the DeepPCB protocol, class-agnostic here because the classical
  detector does not name classes): precision, recall, F1, AP ranked by component area.
  Annotators drew loose boxes of fairly uniform size, while a difference component is
  tight (a 3 px mousebite gives a 3 px box), so raw IoU failed even on found defects
  (F1 about 0.03 at 0.87 hit recall in the smoke test). Detections are grown about
  their centre to the median annotated width and height of the *training* list
  before matching; centres, and so the hit rule, do not change.
- **Hit**: a defect is found if a detection's centre lies in its box. This is what
  matters in production (the site gets reviewed) and does not penalise boxes that are
  tighter than the annotator's.

Also reported: false alarms per image, recall per defect type, and time per image.

## Parameter tuning

Tolerance, minimum component area and opening radius are chosen by hit-F1 on the
first 200 *training* pairs at the mild level with ECC (12 combinations; the whole
grid is saved in `results.json`). The smoke test showed why: at a 20 px area floor,
mousebites (small bites out of a trace edge) were found only 30-50% of the time.

```bash
python scripts/run_refcompare.py --root data/raw/DeepPCB/PCBData --list test.txt \
    --tune 200 --out runs/refcompare --n-jobs 8
```

## Without a reference: PatchCore-style memory

Template comparison needs a registered golden image for every test image. That
holds for die-to-die and die-to-database inspection, but not when there is no
reference (a new layout, a macro defect, an unpatterned area). The usual
reference-free alternative is to learn what normal looks like from defect-free
images. `inspection/patchcore.py` implements the PatchCore recipe (Roth et al.,
CVPR 2022):

1. **Embed**: ImageNet `wide_resnet50_2` (or `resnet18`) `layer2` and `layer3`
   features, each averaged over 3 x 3 neighbours, `layer3` upsampled to the stride-8
   grid, concatenated and reduced to 256 dimensions by a fixed random projection.
2. **Memory**: 200k patches randomly pre-sampled from the defect-free images
   (spread evenly over them), reduced to 10k by greedy k-centre coreset selection.
3. **Score**: nearest-neighbour distance in the bank per patch, upsampled to the
   image and smoothed (sigma 4).
4. **Detect**: threshold the map; each connected region above `min_area` becomes a
   box scored by its peak anomaly.

`scripts/run_patchcore.py` (job `patchcore.sh`) builds the bank from the
**templates of the training pairs** only. Threshold (one of nine quantiles of the
tuning maps) and minimum area are chosen by hit-F1 on the first 100 training pairs
**at each level**, and those pairs' templates are kept out of the bank: a tuning
image whose own template sits in the memory would look more normal than any test
image. Test images get exactly the same perturbations as in `run_refcompare.py`
(same seeds). Nothing is registered: the ground-truth boxes are moved into the
perturbed image's coordinates with the known transform instead. Matching, the
box-size convention and the border margin are the ones above, so the two tables can
be read side by side. The report adds an image-level AUROC (defect test images vs
their never-seen templates, by peak anomaly).

The first run used one threshold, tuned at the mild level, for every level. Recall
then *rose* with misalignment (wide ResNet: 0.03, 0.27, 0.40) while false alarms
went from 0.2 to 12 per image. A reference-free detector cannot be helped by
misalignment. A memory of clean templates has never seen stage noise, blur or gain
drift, so its anomaly scores rise for the whole image: one threshold sits too high
for clean images and too low for noisy ones, and most "hits" at strong were chance
overlaps with a flood of detections. Two changes follow. The threshold is now
calibrated per level, as a tool is calibrated for its imaging recipe. With
`--bank-levels mild strong`, the bank also holds a perturbed copy of each template
per level (own seeds, not the test draws), so normal imaging variation is part of
"normal". The job runs both banks.
