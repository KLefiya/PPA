# Data: WM-811K

## Getting the raw file

The repository does not ship any data. Download `LSWMD.pkl` (about 2 GB) yourself,
for example from the Kaggle mirror of the original MIR Lab release:

```bash
pip install kaggle                       # needs ~/.kaggle/kaggle.json
kaggle datasets download -d qingyi/wm811k-wafer-map -p data/raw --unzip
```

Then build the cached arrays:

```bash
python scripts/prepare_wm811k.py --raw data/raw/LSWMD.pkl --out data/processed
```

This writes `wm811k_canonical.npz` (every wafer, original sizes),
`wm811k_stretch64.npz` and `wm811k_pad64.npz` (labelled wafers, deduplicated,
resized) and `data_report.json`. Later runs read the canonical file and do not need
the pickle.

### If the pickle will not load

`LSWMD.pkl` was written by Python 2 and a 2017-era pandas. The loader first tries
`pandas.read_pickle`, then an unpickler that maps the old pandas module paths
(`pandas.indexes.*`, removed `Int64Index`) onto the installed pandas and applies
Python 2 → 3 renames (`__builtin__` → `builtins`, `copy_reg` → `copyreg`). If both
fail, convert it once in a small legacy environment; the canonical `.npz` it
produces does not depend on pandas. pandas 1.5.3 and numpy 1.26.4 have wheels for
Python 3.10 and 3.11 (on Myriad, load `python/3.11.6` first):

```bash
python3 -m venv /tmp/legacy && source /tmp/legacy/bin/activate
pip install --no-cache-dir "pandas==1.5.3" "numpy==1.26.4" scipy scikit-learn scikit-image lightgbm pyyaml
pip install --no-cache-dir --no-deps -e .
python scripts/prepare_wm811k.py --raw data/raw/LSWMD.pkl --out data/processed --strategies pad
```

## What the loader checks

`data_report.json` compares the loaded counts with the published ones and lists
any mismatch:

| | count |
|---|---|
| wafers | 811,457 |
| labelled | 172,950 |
| official train / test | 54,355 / 118,595 |
| none | 147,431 |
| Edge-Ring / Edge-Loc / Center / Loc | 9,680 / 5,189 / 4,294 / 3,593 |
| Scratch / Random / Donut / Near-full | 1,193 / 866 / 555 / 149 |

It also reports how lots relate to the official split (`lots_in_both_official_splits`
should be 0 if the official split is lot-disjoint) and the distribution of labelled
wafers per lot.

## Decisions

### Exact duplicates

Identical maps occur in WM-811K, including a reported 92 identical maps shared by the
official train and test sets, 3 of them with conflicting labels (*Hidden Clues in
WM-811K*, 2026). The policy, implemented in `reliable_adc/data/dedup.py`:

- **Conflicting labels:** drop every copy. There is no ground truth to pick from.
- **Same label, spans train and test:** drop the test copies, so the official test
  set never contains a map seen in training.
- **Same label, same split:** keep. A defect-free wafer of a common product can
  legitimately look identical to another one, and removing these would distort the
  class balance of `none`.

The counts of each case go into `data_report.json`; `--no-dedup` turns the policy off
for ablations.

### Resizing

Maps range from a few dozen to a few hundred dies per side, so they must be brought
to a common size. Values are categorical (0 no die, 1 pass, 2 fail), so only
nearest-neighbour resizing is used. Two strategies are kept so the choice can be
measured instead of assumed:

- `stretch`: resize height and width independently. Uses the whole canvas, but
  distorts non-square layouts, which changes the apparent shape of Scratch and Loc
  patterns.
- `pad`: keep the aspect ratio, scale the longer side to the target and centre on a
  zero canvas. Geometry is preserved; elongated maps lose some resolution.

The original height, width, die count and failing-die count are stored next to each
resized map. They are needed for the shortcut audit: a model that can predict the
class from die layout or failure count alone is exploiting dataset structure rather
than the defect pattern.
