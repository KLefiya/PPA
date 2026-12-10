# Evaluation splits

```bash
python scripts/make_splits.py --data data/processed/wm811k_pad64.npz --out data/splits
```

| Scheme | Name in code | Test set | Validation set | Lots shared across parts |
|---|---|---|---|---|
| S1 | `random` | stratified 5-fold over wafers | 10% of the rest, stratified | yes (by design) |
| S2 | `lot` | stratified *group* 5-fold, lots as groups | 10% of the rest, by lot | never |
| S3 | `official` | the dataset's `Test` rows | 10% of the official `Training` lots | never, if the official split is lot-disjoint |

## Why three schemes

Wafers of one lot go through the same tools in the same state, so their failure
patterns are strongly correlated. A random split puts sister wafers on both sides,
and the model is partly tested on wafers it has effectively seen. Most published
WM-811K accuracies use random splits. Measuring S1 against S2 shows how much of that
accuracy is lot leakage; S3 adds the dataset's own shift between its train and test
portions.

## Guarantees

- `check_split` fails if parts overlap, contain repeated rows or (for S2/S3) share a
  lot; `make_splits.py` runs it on every fold before saving.
- Each split file stores a fingerprint of the rows it was built for. `load_splits`
  refuses to apply it to a different arrays file (for example after changing the
  dedup policy). Both resize strategies of the same build share one fingerprint.
- `splits_report.json` lists class counts per fold and part. Rare classes (Near-full
  has 149 wafers in total) can be unevenly spread by lot-grouped folds; check this
  report before reading per-class results.
