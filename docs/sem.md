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
| Border shortcut | the dataset description says classes 1-5 have a 3 px black strip on the right, class 6 a 2 px strip | 4 px cropped from every side before anything else; `prepare_carinthia.py` reports the cross-validated AUC of "class 6 vs rest" from edge-strip statistics alone, before and after the crop |
| Dirty masks | 395 masks have intermediate grey values; 2 are RGB and 2 RGBA | read as grayscale, thresholded at 127 |
| No split, no wafer or lot ids | neither dataset defines one | stratified grouped 5-fold, groups = near-duplicate clusters (dHash, Hamming ≤ 8 of 256 bits, transitive) so re-imaged sites never straddle train and test |
| Classes 2 and 5 have 8 and 4 images | class counts | not trained on; kept as "rare/novel defects" in every test fold (decision A+-2) |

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
