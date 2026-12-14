# Reliable Automatic Defect Classification for Wafer Maps

Can a wafer-map defect classifier be trusted after the fab moves on to a new lot?
This repository studies that question on the public WM-811K dataset (with MixedWM38
as a secondary set): how much random splits overstate accuracy, whether predicted
probabilities stay calibrated under lot shift, how many wafers can be classified
automatically at a fixed purity with the rest routed to engineers, and whether
unseen defect patterns can be flagged instead of forced into a known class.

> [Fixed-budget review study](docs/lot_review.md) · Historical predictions show
> clustered errors, but random first-error probes reach few additional errors.
> The linked-lot protocol separates model selection, calibration and evaluation.

## Research questions

1. **Evaluation:** how far do random splits overstate macro-F1 compared with
   lot-disjoint splits?
2. **Calibration and selective prediction:** at 99% purity, what fraction of wafers
   can be auto-classified, and does that hold across lots?
3. **Conformal prediction under lot shift:** does marginal / class-conditional
   coverage survive when exchangeability is broken by lot effects?
4. **Novelty:** can leave-one-class-out patterns be detected without flagging
   harmless dataset differences?

## Repository layout

```
src/reliable_adc/   library code (data, splits, features, models, metrics)
configs/            experiment configs (YAML, composable with `base:`)
scripts/            command-line entry points
jobs/               cluster job scripts (UCL Myriad, single GPU)
docs/               design notes, decisions and failure analyses (start with docs/data.md)
tests/              unit tests (synthetic data only; no dataset needed)
cpp/                C++17 runtime: OpenCV classical pipeline + ONNX Runtime classifier
```

## Quick start

```bash
python scripts/prepare_wm811k.py --raw data/raw/LSWMD.pkl --out data/processed
python scripts/make_splits.py --data data/processed/wm811k_pad64.npz --out data/splits
python scripts/run_classical.py --data data/processed/wm811k_pad64.npz --splits data/splits \
    --out runs/classical/lgbm_pattern
python scripts/train_cnn.py --config configs/cnn/base.yaml split.scheme=lot split.fold=0
```

On UCL Myriad, use the ready-made Slurm jobs in [`jobs/myriad/`](jobs/myriad/README.md).
Design notes: [data](docs/data.md), [splits](docs/splits.md),
[baselines](docs/baselines.md), [CNN](docs/cnn.md),
[reference-comparison inspection](docs/inspection.md), [SEM review images](docs/sem.md) and
[C++ deployment](docs/deploy.md) (A+), [decision log](docs/decisions.md),
[domain glossary](docs/glossary.md).

## Setup

```bash
python -m venv .venv && source .venv/bin/activate
make install        # pip install -e ".[train,dev]"
make check          # ruff + mypy + pytest
```

## Data

Raw datasets are **not** redistributed in this repository. Neither WM-811K nor
MixedWM38 ships with a clear licence, so they are treated as academic-use data:
download them from the original sources, cite the original papers, and keep them
outside version control (`data/` is git-ignored).

- **WM-811K:** M.-J. Wu, J.-S. R. Jang, J.-L. Chen, "Wafer Map Failure Pattern
  Recognition and Similarity Ranking for Large-Scale Data Sets," *IEEE Transactions
  on Semiconductor Manufacturing*, 28(1), 2015.
- **MixedWM38:** J. Wang, C. Xu, Z. Yang, J. Zhang, X. Li, "Deformable Convolutional
  Networks for Efficient Mixed-Type Wafer Defect Pattern Recognition," *IEEE
  Transactions on Semiconductor Manufacturing*, 33(4), 2020.

## Licence

Code is released under the MIT licence. The licence covers the code only, not any
dataset.
