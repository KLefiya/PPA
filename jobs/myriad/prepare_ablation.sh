#!/bin/bash
# CPU job: ablation caches for A+ round 2 (never used for the main results), plus
# the near-duplicate radius sweep.
#   ablation_nocrop: the border strip that leaks class 6 is kept (--crop 0)
#   ablation_random: folds ignore near-duplicate groups (--split random)
#   sbatch jobs/myriad/prepare_ablation.sh
#SBATCH --job-name=ppa_prepare_ablation
#SBATCH --ntasks=1
#SBATCH --cpus-per-task=8
#SBATCH --mem=24G
#SBATCH --time=02:00:00
#SBATCH --output=logs/%x_%j.out
set -euo pipefail
cd "$SLURM_SUBMIT_DIR"
# shellcheck disable=SC1091
source jobs/myriad/env.sh
export OMP_NUM_THREADS=1 OPENBLAS_NUM_THREADS=1
RAW=data/raw/carinthia_s/data

python scripts/prepare_carinthia.py --data "$RAW" --out data/processed/ablation_nocrop \
  --size 256 --crop 0 --n-jobs "$SLURM_CPUS_PER_TASK"
python scripts/prepare_carinthia.py --data "$RAW" --out data/processed/ablation_random \
  --size 256 --split random --n-jobs "$SLURM_CPUS_PER_TASK"
# the ablation caches store the dHash bits (same standard-crop hashes as the main cache)
python scripts/dup_radius_sweep.py --data data/processed/ablation_random/carinthia_256.npz \
  --out runs/dup_radius_sweep
