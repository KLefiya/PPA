#!/bin/bash
# Start with fold 0. Submit folds 1-4 only after checking the first verified.json.
#SBATCH --job-name=ppa_review
#SBATCH --ntasks=1
#SBATCH --cpus-per-task=4
#SBATCH --mem=24G
#SBATCH --gres=gpu:1
#SBATCH --time=04:00:00
#SBATCH --output=logs/%x_%A_%a.out
set -euo pipefail
umask 077
cd "$SLURM_SUBMIT_DIR"
source jobs/myriad/env.sh
export PYTHONPATH="$PWD/src${PYTHONPATH:+:$PYTHONPATH}"
export OMP_NUM_THREADS=2 OPENBLAS_NUM_THREADS=1 MKL_NUM_THREADS=2
export TMPDIR="$PWD/runs/tmp_$SLURM_JOB_ID"
mkdir -m 700 "$TMPDIR"
python -c 'from pathlib import Path; import reliable_adc; print(reliable_adc.__file__); assert Path(reliable_adc.__file__).resolve().is_relative_to(Path.cwd() / "src")'
nvidia-smi --query-gpu=name,memory.total,driver_version --format=csv,noheader
python -u scripts/train_review_fold.py "${1:?expected fold directory}" "${SLURM_ARRAY_TASK_ID:?expected array index}"
