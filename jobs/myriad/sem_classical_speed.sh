#!/bin/bash
# CPU job: cheaper denoising for the classical SEM pipeline. Sweeps every preset
# for Dice and single-thread latency, then reruns the classical baseline with each
# faster preset to see what classification loses.
#   sbatch jobs/myriad/sem_classical_speed.sh
#SBATCH --job-name=ppa_sem_classical_speed
#SBATCH --ntasks=1
#SBATCH --cpus-per-task=16
#SBATCH --mem=16G
#SBATCH --time=04:00:00
#SBATCH --output=logs/%x_%j.out
set -euo pipefail
cd "$SLURM_SUBMIT_DIR"
# shellcheck disable=SC1091
source jobs/myriad/env.sh
export OMP_NUM_THREADS=1 OPENBLAS_NUM_THREADS=1 OPENCV_FOR_THREADS_NUM=1
DATA=data/processed/carinthia_256.npz
OUT=runs/sem_classical_speed

python scripts/classical_speed_sweep.py --data "$DATA" --out "$OUT" --n-jobs "$SLURM_CPUS_PER_TASK"
for preset in nlm_s11 nlm_t3s7 bilateral median; do
  python scripts/run_sem_classical.py --data "$DATA" --folds data/processed/carinthia_folds.npz \
    --out "$OUT/$preset" --preset "$preset" --n-jobs "$SLURM_CPUS_PER_TASK"
done
