#!/bin/bash
# CPU job: export the fold-0 DINOv2, ResNet-50 and ResNet-18 runs with their
# embedding output, build each novelty gate (scripts/build_sem_gate.py), and, if
# SEM_INFER_BIN points at a built cpp/ sem_infer, check the C++ gate against
# Python on 200 test images plus every held-out novel-class image.
#   SEM_INFER_BIN=cpp/build/sem_infer sbatch jobs/myriad/sem_gate.sh
#SBATCH --job-name=ppa_sem_gate
#SBATCH --ntasks=1
#SBATCH --cpus-per-task=4
#SBATCH --mem=16G
#SBATCH --time=02:00:00
#SBATCH --output=logs/%x_%j.out
set -euo pipefail
cd "$SLURM_SUBMIT_DIR"
# shellcheck disable=SC1091
source jobs/myriad/env.sh
export OMP_NUM_THREADS=4 OPENBLAS_NUM_THREADS=4
D=deploy/gate
OUT=runs/sem_gate
mkdir -p "$D" "$OUT"
DATA=data/processed/carinthia_256.npz

for arch in dinov2_vits14 resnet50 resnet18; do
  run=runs/sem/${arch}_f0_weighted_ce_s0
  python scripts/export_sem_onnx.py "$run" --out "$D/${arch}_f0.onnx"
  python scripts/build_sem_gate.py "$D/${arch}_f0.onnx" --data "$DATA" \
    --out "$D/${arch}_f0.gate"
  cp "$D/${arch}_f0.gate.json" "$OUT/${arch}_gate.json"
done

if [[ -n "${SEM_INFER_BIN:-}" ]]; then
  python - "$DATA" runs/sem/resnet18_f0_weighted_ce_s0 "$OUT/list.txt" <<'PY'
import sys
from pathlib import Path

import numpy as np

from reliable_adc.sem.data import load_arrays

data, run, out = sys.argv[1], Path(sys.argv[2]), Path(sys.argv[3])
names = load_arrays(Path(data)).name
with np.load(run / "logits.npz") as z:
    idx = np.r_[z["test_index"][:200], z["novel_index"]]
root = Path("data/raw/carinthia_s/data/images")
paths = [root / (n if str(n).endswith(".jpg") else f"{n}.jpg") for n in names[idx]]
missing = [p for p in paths if not p.exists()]
if missing:
    sys.exit(f"{len(missing)} images missing, e.g. {missing[0]}")
out.write_text("\n".join(map(str, paths)) + "\n")
PY
  for arch in dinov2_vits14 resnet50 resnet18; do
    python scripts/check_cpp_parity.py --binary "$SEM_INFER_BIN" --images "$OUT/list.txt" \
      --model "$D/${arch}_f0.onnx" --gate "$D/${arch}_f0.gate" --preset bilateral \
      --repeat 5 --out "$OUT/parity_${arch}"
  done
fi
