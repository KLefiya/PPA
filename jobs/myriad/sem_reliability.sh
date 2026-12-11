#!/bin/bash
# CPU job: A+ reliability layer over every finished SEM run (classical folds, deep
# runs, and seed ensembles built on the fly).
#   sbatch jobs/myriad/sem_reliability.sh
#SBATCH --job-name=ppa_sem_reliability
#SBATCH --ntasks=1
#SBATCH --cpus-per-task=4
#SBATCH --mem=16G
#SBATCH --time=01:00:00
#SBATCH --output=logs/%x_%j.out
set -euo pipefail
cd "$SLURM_SUBMIT_DIR"
# shellcheck disable=SC1091
source jobs/myriad/env.sh

python scripts/evaluate_sem_reliability.py runs/sem --out runs/sem_reliability
