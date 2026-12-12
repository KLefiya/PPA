#!/bin/bash
# CPU job: leave-one-class-out novelty test on the frozen embeddings that
# sem_fewshot.sh wrote to runs/sem/features (run that first).
#   sbatch jobs/myriad/sem_loco.sh
#SBATCH --job-name=ppa_sem_loco
#SBATCH --ntasks=1
#SBATCH --cpus-per-task=4
#SBATCH --mem=16G
#SBATCH --time=01:00:00
#SBATCH --output=logs/%x_%j.out
set -euo pipefail
cd "$SLURM_SUBMIT_DIR"
# shellcheck disable=SC1091
source jobs/myriad/env.sh
export OMP_NUM_THREADS=4 OPENBLAS_NUM_THREADS=4

python scripts/run_sem_loco.py --data data/processed/carinthia_256.npz \
  --folds data/processed/carinthia_folds.npz \
  --features runs/sem/features/dinov2_vits14.npz runs/sem/features/resnet50.npz \
  --out runs/sem/loco
