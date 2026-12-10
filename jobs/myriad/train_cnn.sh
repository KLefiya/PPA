#!/bin/bash
# GPU array job: one CNN run per manifest line, one GPU per task.
#   N=$(grep -cv '^#' jobs/myriad/manifests/m1_cnn.txt)
#   sbatch --array=1-$N jobs/myriad/train_cnn.sh jobs/myriad/manifests/m1_cnn.txt
# Runs checkpoint every epoch, so resubmitting the same array resumes unfinished
# runs and skips finished ones.
#SBATCH --job-name=ppa_cnn
#SBATCH --ntasks=1
#SBATCH --cpus-per-task=4
#SBATCH --mem=24G
#SBATCH --gres=gpu:1
#SBATCH --time=04:00:00
#SBATCH --output=logs/%x_%A_%a.out
set -euo pipefail
MANIFEST=${1:?usage: sbatch --array=1-N train_cnn.sh <manifest>}
cd "$SLURM_SUBMIT_DIR"
# shellcheck disable=SC1091
source jobs/myriad/env.sh

LINE=$(grep -v '^#' "$MANIFEST" | sed -n "${SLURM_ARRAY_TASK_ID}p")
[ -n "$LINE" ] || { echo "no line $SLURM_ARRAY_TASK_ID in $MANIFEST"; exit 1; }
echo "task $SLURM_ARRAY_TASK_ID on $(hostname): $LINE"
nvidia-smi --query-gpu=name,memory.total --format=csv,noheader

# shellcheck disable=SC2086  # LINE holds several key=value overrides
python scripts/train_cnn.py --config configs/cnn/base.yaml $LINE
