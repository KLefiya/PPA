#!/bin/bash
# CPU job: A+ part 2 classical baseline (NLM denoise, background flattening, Otsu
# segmentation, region + texture features, LightGBM) on the 5 Carinthia folds.
#   sbatch jobs/myriad/sem_classical.sh      (after prepare_carinthia.sh)
#SBATCH --job-name=ppa_sem_classical
#SBATCH --ntasks=1
#SBATCH --cpus-per-task=16
#SBATCH --mem=16G
#SBATCH --time=02:00:00
#SBATCH --output=logs/%x_%j.out
set -euo pipefail
cd "$SLURM_SUBMIT_DIR"
# shellcheck disable=SC1091
source jobs/myriad/env.sh
export OMP_NUM_THREADS=1 OPENBLAS_NUM_THREADS=1 OPENCV_FOR_THREADS_NUM=1

python scripts/run_sem_classical.py --data data/processed/carinthia_256.npz \
  --folds data/processed/carinthia_folds.npz --out runs/sem/classical --n-jobs "$SLURM_CPUS_PER_TASK"
