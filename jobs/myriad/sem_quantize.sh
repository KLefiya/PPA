#!/bin/bash
# CPU job: export the fold-0 DINOv2, ResNet-50 and ResNet-18 runs, quantize each to
# INT8 (dynamic, static and static_safe) and compare accuracy, calibration,
# selective risk and single-thread latency with FP32.
#   sbatch jobs/myriad/sem_quantize.sh
#SBATCH --job-name=ppa_sem_quantize
#SBATCH --ntasks=1
#SBATCH --cpus-per-task=4
#SBATCH --mem=64G
#SBATCH --time=04:00:00
#SBATCH --output=logs/%x_%j.out
set -euo pipefail
cd "$SLURM_SUBMIT_DIR"
# shellcheck disable=SC1091
source jobs/myriad/env.sh
export OMP_NUM_THREADS=4 OPENBLAS_NUM_THREADS=4
D=deploy/quant
mkdir -p "$D"

specs=()
for arch in dinov2_vits14 resnet50 resnet18; do
  run=runs/sem/${arch}_f0_weighted_ce_s0
  python scripts/export_sem_onnx.py "$run" --out "$D/${arch}_f0.onnx"
  specs+=("${arch}=$D/${arch}_f0.onnx")
done
python scripts/quantize_sem_onnx.py --data data/processed/carinthia_256.npz \
  --out runs/sem_quant "${specs[@]}"
