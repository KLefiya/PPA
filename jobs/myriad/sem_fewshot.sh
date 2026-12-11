#!/bin/bash
# GPU job: frozen DINOv2 / ResNet-50 embeddings of every Carinthia image, then the
# few-shot probe curves (kNN and logistic regression) on the CPU.
#   sbatch jobs/myriad/sem_fewshot.sh
#SBATCH --job-name=ppa_sem_fewshot
#SBATCH --ntasks=1
#SBATCH --cpus-per-task=8
#SBATCH --mem=24G
#SBATCH --gres=gpu:1
#SBATCH --time=02:00:00
#SBATCH --output=logs/%x_%j.out
set -euo pipefail
cd "$SLURM_SUBMIT_DIR"
# shellcheck disable=SC1091
source jobs/myriad/env.sh
export HF_HUB_OFFLINE=1
DATA=data/processed/carinthia_256.npz

for ARCH in dinov2_vits14 resnet50; do
  python scripts/extract_sem_features.py --data "$DATA" --arch "$ARCH" --out runs/sem/features
done
python scripts/run_fewshot.py --data "$DATA" --folds data/processed/carinthia_folds.npz \
  --features runs/sem/features/dinov2_vits14.npz runs/sem/features/resnet50.npz \
  --out runs/sem/fewshot
