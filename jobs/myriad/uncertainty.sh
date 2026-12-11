#!/bin/bash
# CPU job: M2 post-hoc uncertainty over every finished CNN run's saved logits.
#   sbatch jobs/myriad/uncertainty.sh
#SBATCH --job-name=ppa_uncertainty
#SBATCH --ntasks=1
#SBATCH --cpus-per-task=4
#SBATCH --mem=16G
#SBATCH --time=04:00:00
#SBATCH --output=logs/%x_%j.out
set -euo pipefail
cd "$SLURM_SUBMIT_DIR"
# shellcheck disable=SC1091
source jobs/myriad/env.sh

python scripts/ensemble_runs.py runs/cnn
python scripts/evaluate_uncertainty.py runs/cnn --out runs/uncertainty
cat runs/uncertainty/summary.md
