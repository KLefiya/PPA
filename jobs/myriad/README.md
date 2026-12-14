# Running the experiments on UCL Myriad

These scripts target the Slurm half of Myriad (`myriad-ng.rc.ucl.ac.uk`). Every GPU
job asks for one GPU and no node type, so it can start on any free V100 or A100.

## 1. One-time setup (login node)

```bash
ssh <ucl-id>@myriad-ng.rc.ucl.ac.uk
git clone https://github.com/KLefiya/PPA.git && cd PPA
bash jobs/myriad/setup_env.sh          # python/3.11.6 module + virtualenv in ~/venvs/ppa
mkdir -p data/raw logs
# copy LSWMD.pkl into data/raw/ (see docs/data.md for where to get it)
```

## 2. Data and splits (CPU, ~1 h)

```bash
sbatch jobs/myriad/prepare.sh
```

Check the end of `logs/ppa_prepare_<jobid>.out`: "count mismatches: none" means the
pickle loaded with the published counts. If the job fails while unpickling, follow
the `pandas<2` fallback in `docs/data.md`.

## 3. Baselines (can run at the same time)

```bash
sbatch jobs/myriad/classical.sh                                   # CPU, LightGBM + shortcut audit
N=$(grep -cv '^#' jobs/myriad/manifests/m1_cnn.txt)                # 49 runs
sbatch --array=1-$N jobs/myriad/train_cnn.sh jobs/myriad/manifests/m1_cnn.txt
```

The CNN grid is S1 (5 folds) + S2 (5 folds) + S3 (1) for each of four losses, plus a
`stretch` vs `pad` resize ablation on S2. Each task checkpoints every epoch; if
tasks hit the time limit or are pre-empted, submit the same command again: finished
runs are skipped and unfinished ones resume. To cap how many run at once, use
`--array=1-$N%10`.

## 4. Results

```bash
source jobs/myriad/env.sh
cat runs/classical/lgbm_pattern/summary.md runs/classical/lgbm_shortcut/summary.md
python scripts/summarise_cnn.py runs/cnn > runs/cnn/summary.md
```

Send back `data/processed/data_report.json`, `data/splits/splits_report.json`, the
two classical `results.json` files and `runs/cnn/summary.md`; they are small and
contain no raw data.

## 5. M2: post-hoc uncertainty (CPU, needs finished CNN runs)

```bash
sbatch jobs/myriad/uncertainty.sh
```

It reads every `runs/cnn/*/logits.npz`, writes one JSON per run and
`runs/uncertainty/summary.md`, and prints the summary at the end of
`logs/ppa_uncertainty_<jobid>.out`. Send back `summary.md`; the per-run JSON files
(risk-coverage curves, conformal details) are small too. See `docs/uncertainty.md`.

Deep ensembles: train seeds 1-4 of the official runs and the lot fold-0 CE control
(16 GPU tasks), then rerun the uncertainty job. It first combines every group of
finished seeds into `runs/cnn/<run>_ens<n>/` (`scripts/ensemble_runs.py`).

```bash
N=$(grep -cv '^#' jobs/myriad/manifests/m2_ensemble.txt)
sbatch --array=1-$N --constraint="L|U|V|F" jobs/myriad/train_cnn.sh jobs/myriad/manifests/m2_ensemble.txt
```

## 6. A+ part 1: reference-comparison inspection (CPU)

```bash
git clone --depth 1 https://github.com/tangsanli5201/DeepPCB data/raw/DeepPCB
source jobs/myriad/env.sh && pip install --no-cache-dir -e ".[train,dev]"   # adds OpenCV
sbatch jobs/myriad/refcompare.sh
```

Send back `runs/refcompare/summary.md` and `results.json`. See `docs/inspection.md`.

## 7. A+ part 2: Carinthia data (CPU)

Unzip Carinthia-S `data.zip` into `data/raw/carinthia_s/` (it holds `data/carinthia-s.csv`,
`data/images/`, `data/masks/`), then:

```bash
sbatch jobs/myriad/prepare_carinthia.sh
```

Send back `data/processed/carinthia_report.json`. See `docs/sem.md`.

Classical baseline (CPU), after the prepare job:

```bash
sbatch jobs/myriad/sem_classical.sh      # -> runs/sem/classical/summary.md
```

## 8. A+ part 2: deep models (GPU)

Compute nodes do not download anything. Once, on the login node, update the venv
(adds `timm`) and fetch the pre-trained weights into the shared caches:

```bash
source jobs/myriad/env.sh && pip install --no-cache-dir -e ".[train,dev]"
python -c "from reliable_adc.sem.models import build_backbone as b; [b(a, True, 224) for a in ('dinov2_vits14', 'resnet50', 'resnet18')]"
python -c "from reliable_adc.sem.unet import UNet; UNet(pretrained=True)"     # ResNet-34 encoder
```

Then:

```bash
sbatch jobs/myriad/sem_fewshot.sh                                   # frozen probes
N=$(grep -cv '^#' jobs/myriad/manifests/a1_sem.txt)                  # 50 runs
sbatch --array=1-$N jobs/myriad/train_sem.sh jobs/myriad/manifests/a1_sem.txt
sbatch --array=1-5 jobs/myriad/train_unet.sh jobs/myriad/manifests/a1_unet.txt   # segmentation
```

## 9. A+ reliability layer (CPU, after the SEM runs)

```bash
sbatch jobs/myriad/sem_reliability.sh    # -> runs/sem_reliability/summary.md
sbatch jobs/myriad/sem_loco.sh           # leave-one-class-out novelty -> runs/sem/loco/summary.md
```

## 10. A+ round 2: ablations

```bash
sbatch jobs/myriad/prepare_ablation.sh   # ablation caches + dHash radius sweep (CPU)
N=$(grep -cv '^#' jobs/myriad/manifests/a2_ablation.txt)
sbatch --array=1-$N jobs/myriad/train_sem.sh jobs/myriad/manifests/a2_ablation.txt
sbatch jobs/myriad/sem_ablation.sh       # after the array -> runs/sem_ablation/ablation.md
```

## 11. A+ round 2: INT8 deployment (CPU, after the SEM runs)

```bash
sbatch jobs/myriad/sem_quantize.sh       # FP32 vs INT8 dynamic/static -> runs/sem_quant/quant.md
sbatch jobs/myriad/sem_classical_speed.sh  # denoising presets -> runs/sem_classical_speed/speed.md
```

## 12. A+ round 2: reference-free inspection on DeepPCB (GPU)

Once, on the login node, fetch the backbones:

```bash
python -c "from reliable_adc.inspection.patchcore import PatchEmbedder as P; P('wide_resnet50_2'); P('resnet18')"
sbatch jobs/myriad/patchcore.sh          # -> runs/patchcore/<arch>/summary.md
```

## 13. A+ round 3: novelty gate in the C++ runtime (CPU)

Build `cpp/` first (see `docs/deploy.md`; the conda-forge OpenCV and ONNX Runtime
`lib/` must be on `LD_LIBRARY_PATH`), then:

```bash
SEM_INFER_BIN=cpp/build/sem_infer sbatch jobs/myriad/sem_gate.sh  # -> runs/sem_gate/
```

## Notes

- **Environment:** following UCL's *Installing Software* guide, the venv is built on
  the centrally provided `python/3.11.6` module (new `ucl-stack/2026-07`), and every
  job loads the same module before activating it via `jobs/myriad/env.sh`. If the
  module names change, set `PPA_STACK_MODULES` / `PPA_PYTHON_MODULE`.

- **Old (SGE) half of Myriad:** the same commands work inside an SGE script with
  `#$ -l gpu=1`, `#$ -l h_rt=4:00:00`, `#$ -l mem=24G`, `#$ -t 1-49` and
  `$SGE_TASK_ID` in place of `$SLURM_ARRAY_TASK_ID`.
- **GPU type:** to pin a type, add `--constraint=L` (4x A100 40G nodes) or
  `--constraint=E` (V100). V100 has no bf16, so mixed precision falls back to fp16
  with loss scaling automatically.
- **Wall time:** a ResNet-18 run on 64x64 maps is expected to take well under the
  4 h requested; adjust after the first runs report their epoch times
  (`seconds` in `history.jsonl`).
