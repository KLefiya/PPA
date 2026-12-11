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
