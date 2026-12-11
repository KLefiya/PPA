#!/bin/bash
# GPU array job: one U-Net fold per manifest line, one GPU per task.
#   N=$(grep -cv '^#' jobs/myriad/manifests/a1_unet.txt)
#   sbatch --array=1-$N jobs/myriad/train_unet.sh jobs/myriad/manifests/a1_unet.txt
# Finished folds are skipped and unfinished ones restart (a fold takes minutes).
#SBATCH --job-name=ppa_unet
#SBATCH --ntasks=1
#SBATCH --cpus-per-task=4
#SBATCH --mem=24G
#SBATCH --gres=gpu:1
#SBATCH --time=04:00:00
#SBATCH --output=logs/%x_%A_%a.out
set -euo pipefail
MANIFEST=${1:?usage: sbatch --array=1-N train_unet.sh <manifest>}
cd "$SLURM_SUBMIT_DIR"
# shellcheck disable=SC1091
source jobs/myriad/env.sh
# Pre-trained weights are fetched on the login node (see README); never download here.
export HF_HUB_OFFLINE=1

LINE=$(grep -v '^#' "$MANIFEST" | sed -n "${SLURM_ARRAY_TASK_ID}p")
[ -n "$LINE" ] || { echo "no line $SLURM_ARRAY_TASK_ID in $MANIFEST"; exit 1; }
echo "task $SLURM_ARRAY_TASK_ID on $(hostname): $LINE"
nvidia-smi --query-gpu=name,memory.total --format=csv,noheader

# shellcheck disable=SC2086  # LINE holds several key=value overrides
python scripts/train_unet.py --config configs/sem/unet.yaml $LINE
