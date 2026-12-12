#!/bin/bash
# GPU job: reference-free PatchCore-style inspection on DeepPCB, scored like the
# template comparison (refcompare.sh) at every misalignment level.
# Fetch the backbone on the login node first (see README, step 12).
#   sbatch jobs/myriad/patchcore.sh
#SBATCH --job-name=ppa_patchcore
#SBATCH --ntasks=1
#SBATCH --cpus-per-task=4
#SBATCH --mem=32G
#SBATCH --gres=gpu:1
#SBATCH --time=04:00:00
#SBATCH --output=logs/%x_%j.out
set -euo pipefail
cd "$SLURM_SUBMIT_DIR"
# shellcheck disable=SC1091
source jobs/myriad/env.sh
nvidia-smi --query-gpu=name,memory.total --format=csv,noheader

# clean bank (training templates only) and a bank that has also seen perturbed copies
for arch in wide_resnet50_2 resnet18; do
  python scripts/run_patchcore.py --root data/raw/DeepPCB/PCBData --list test.txt \
    --arch "$arch" --tune 100 --device cuda --out "runs/patchcore/$arch"
  python scripts/run_patchcore.py --root data/raw/DeepPCB/PCBData --list test.txt \
    --arch "$arch" --tune 100 --device cuda --bank-levels mild strong \
    --out "runs/patchcore/${arch}_augbank"
done
