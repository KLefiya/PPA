#!/bin/bash
# CPU job: LightGBM baseline on pattern features, then the shortcut audit.
#   sbatch jobs/myriad/classical.sh
#SBATCH --job-name=ppa_classical
#SBATCH --ntasks=1
#SBATCH --cpus-per-task=16
#SBATCH --mem=32G
#SBATCH --time=08:00:00
#SBATCH --output=logs/%x_%j.out
set -euo pipefail
source "${VENV:-$HOME/venvs/ppa}/bin/activate"
cd "$SLURM_SUBMIT_DIR"

DATA=data/processed/wm811k_pad64.npz
python scripts/run_classical.py --data "$DATA" --splits data/splits \
  --out runs/classical/lgbm_pattern --n-jobs "$SLURM_CPUS_PER_TASK"
python scripts/run_classical.py --data "$DATA" --splits data/splits \
  --features shortcut --out runs/classical/lgbm_shortcut --n-jobs "$SLURM_CPUS_PER_TASK"
