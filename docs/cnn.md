# CNN baseline

```bash
python scripts/train_cnn.py --config configs/cnn/base.yaml split.scheme=lot split.fold=0
```

## Design decisions

- **Input encoding:** one-hot channels for no-die / pass / fail. A single channel
  with values 0, 1, 2 would tell the network that "pass" lies halfway between "no
  die" and "fail".
- **Stem:** ResNet-18 with a 3x3 stride-1 first conv and no max-pool. The ImageNet
  stem would reduce a 64x64 map to 16x16 before the first block.
- **Augmentation:** the eight rotations and flips of the square (D4). They keep each
  die's distance from the wafer centre, so Center, Donut, Edge-Ring, Edge-Loc and Loc
  stay valid. Translations and crops are excluded because they would turn a Loc into
  an Edge-Loc. A test checks that the augmentation preserves radii.
- **Imbalance:** four losses are compared (plain CE, square-root class-weighted CE,
  focal, logit-adjusted). No resampling, so that predicted probabilities keep their
  meaning for calibration work in M2.
- **Model selection:** early stopping on validation macro-F1, which is the headline
  metric. The validation set comes from the same split scheme, so S2/S3 runs never
  select on a lot that also appears in training.
- **Data on the GPU:** the whole split is ~0.7 GB as uint8, so it is moved to the GPU
  once and batched there; encoding and augmentation run on the batch.
- **Outputs:** logits (not probabilities) for the validation and test sets are saved
  so that temperature scaling and conformal calibration can be fitted later without
  retraining.
