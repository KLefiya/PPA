# Post-hoc uncertainty (M2)

`reliable_adc.uncertainty` works on arrays of logits or probabilities, so it runs on
the `logits.npz` files that M1 training saved. Calibration data is always the
validation slice (lots disjoint from training); evaluation is the test slice.

| Module | What it does | Key output |
|---|---|---|
| `calibration` | Temperature scaling: one `T` fitted by NLL on validation logits | calibrated probabilities, same argmax |
| `selective` | Accept a prediction when its confidence clears a threshold | risk–coverage curve, AURC, threshold for a target error rate |
| `conformal` | Split conformal sets with LAC or APS scores, marginal or per class | coverage, mean set size, per-class coverage |

## Fab vocabulary

- **Coverage** = share classified automatically = 1 − rejection rate (拒判率).
- **Selective risk** = error rate among the automatically classified = 1 − purity (纯度).
- A threshold is chosen on validation for a target risk (for example 1%), then
  checked on test: under shift the realised risk can exceed the target, and
  measuring by how much is the point.

## Guarantees and what breaks them

- `threshold_for_risk(..., delta=0.05)` uses a Clopper–Pearson upper bound, so
  the chosen threshold keeps risk under the target on new data from the *same*
  distribution with probability about 95%. It is not corrected for the search
  over thresholds.
- Conformal sets cover the true class with probability ≥ 1 − α on average over
  calibration draws when calibration and test data are exchangeable. The
  class-conditional variant gives that per class. Lot shift and the S3 split
  break exchangeability; M2 reports how far coverage falls.
- APS is non-randomised, so sets are deterministic and slightly conservative.
