# Baselines

## Classical: Wu et al. features + LightGBM

```bash
python scripts/run_classical.py --data data/processed/wm811k_pad64.npz \
    --splits data/splits --out runs/classical/lgbm_pattern
```

Features (`reliable_adc/features.py`), computed on the resized map:

| group | size | what it captures |
|---|---|---|
| `density` | 13 | failure fraction in a 3x3 centre grid and four edge bands |
| `radon` | 40 | mean and std of the Radon transform over angles, resampled to 20 points each; lines and rings |
| `geometry` | 7 | largest connected failure region: area, perimeter, axis lengths, eccentricity, solidity; region count |

LightGBM uses balanced class weights and early-stops on the validation part of each
split. Features are cached next to the arrays file (`*.features_<group>.npz`, with
the identity of the data they were computed from, so a rebuilt arrays file never
reuses stale features); the
first extraction over the 172k labelled maps takes a few minutes on 8 cores.

Deviations from the original paper, all deliberate:

- Features are computed on the resized 64x64 map, not the native grid, so that the
  classical and CNN baselines see the same input.
- Gradient-boosted trees replace the paper's SVM: they handle the mixed-scale
  features without tuning and scale to 172k wafers on CPU.
- The Radon transform uses 2-degree steps (90 angles).

## Shortcut audit

```bash
python scripts/run_classical.py --data data/processed/wm811k_pad64.npz \
    --splits data/splits --features shortcut --out runs/classical/lgbm_shortcut
```

`shortcut` features describe the wafer, not the defect: die count, failing-die
count, failing fraction and the original map height and width. Two things can make
them predictive without any pattern information:

- **Failure count:** Near-full and Random wafers have many failing dies, `none`
  wafers few, regardless of where they are.
- **Layout:** if some products (map sizes) are dominated by one class, the map size
  identifies the class. Lots belong to one product, so this effect should be much
  stronger under S1 than under S2.

Read the result as a floor: any model that does not clearly beat it on S2/S3 has
not shown that it uses the defect pattern.

## Outputs

Each run writes `results.json` (per-fold metrics, per-class recall, confusion
matrices, macro-F1 with a 95% lot-bootstrap CI), `summary.md` (mean ± std over
folds per scheme) and test-set probabilities per fold in `preds/`. The saved
probabilities feed the calibration and selective-prediction work in M2.

Confidence intervals resample whole lots. Wafers of a lot are correlated, so a
wafer-level bootstrap would give intervals that are too narrow; a unit test checks
this on synthetic data.
