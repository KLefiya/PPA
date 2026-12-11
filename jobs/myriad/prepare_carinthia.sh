#!/bin/bash
# CPU job: A+ part 2 data. Cache Carinthia-S (cropped, 256 px, masks), group
# near-duplicates, build 5 folds and audit the border shortcut.
#   data/raw/carinthia_s/data/ must hold carinthia-s.csv, images/ and masks/
#   sbatch jobs/myriad/prepare_carinthia.sh
#SBATCH --job-name=ppa_prepare_carinthia
#SBATCH --ntasks=1
#SBATCH --cpus-per-task=8
#SBATCH --mem=16G
#SBATCH --time=01:00:00
#SBATCH --output=logs/%x_%j.out
set -euo pipefail
cd "$SLURM_SUBMIT_DIR"
# shellcheck disable=SC1091
source jobs/myriad/env.sh
export OMP_NUM_THREADS=1 OPENBLAS_NUM_THREADS=1

python scripts/prepare_carinthia.py --data data/raw/carinthia_s/data --out data/processed \
  --size 256 --n-jobs "$SLURM_CPUS_PER_TASK"
