#!/bin/bash
# CPU job: compare the ablation runs with the main DINOv2 runs (bootstrap CIs,
# paired differences, near-duplicate twins). Run after the a2_ablation array.
#   sbatch jobs/myriad/sem_ablation.sh
#SBATCH --job-name=ppa_sem_ablation
#SBATCH --ntasks=1
#SBATCH --cpus-per-task=2
#SBATCH --mem=8G
#SBATCH --time=00:30:00
#SBATCH --output=logs/%x_%j.out
set -euo pipefail
cd "$SLURM_SUBMIT_DIR"
# shellcheck disable=SC1091
source jobs/myriad/env.sh
A=runs/sem_ablation_runs

python scripts/analyse_sem_ablation.py --data data/processed/carinthia_256.npz \
  --out runs/sem_ablation \
  "main=runs/sem/dinov2_vits14_f*_weighted_ce_s0" \
  "ce_loss=$A/ce/dinov2_vits14_f*" \
  "no_augment=$A/noaug/dinov2_vits14_f*" \
  "no_crop=$A/nocrop/dinov2_vits14_f*" \
  "random_split=$A/random/dinov2_vits14_f*" \
  "resnet50=runs/sem/resnet50_f*_weighted_ce_s0" \
  "resnet18_scratch=runs/sem/resnet18_f*_weighted_ce_s0"
