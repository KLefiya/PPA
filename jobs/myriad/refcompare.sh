#!/bin/bash
# CPU job: A+ part 1, reference-comparison inspection on DeepPCB under simulated
# misalignment (3 levels x 3 registration methods on the 500 test pairs).
#   git clone --depth 1 https://github.com/tangsanli5201/DeepPCB data/raw/DeepPCB
#   pip install -e ".[train,dev]"   # once, picks up opencv-python-headless
#   sbatch jobs/myriad/refcompare.sh
#SBATCH --job-name=ppa_refcompare
#SBATCH --ntasks=1
#SBATCH --cpus-per-task=16
#SBATCH --mem=16G
#SBATCH --time=02:00:00
#SBATCH --output=logs/%x_%j.out
set -euo pipefail
cd "$SLURM_SUBMIT_DIR"
# shellcheck disable=SC1091
source jobs/myriad/env.sh
# Each worker is one process; keep OpenCV and BLAS from oversubscribing the cores.
export OMP_NUM_THREADS=1 OPENBLAS_NUM_THREADS=1 OPENCV_FOR_THREADS_NUM=1

python scripts/run_refcompare.py --root data/raw/DeepPCB/PCBData --list test.txt \
  --tune 200 --out runs/refcompare --n-jobs "$SLURM_CPUS_PER_TASK"
