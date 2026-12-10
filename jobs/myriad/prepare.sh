#!/bin/bash
# CPU job: build cached arrays and S1/S2/S3 splits from LSWMD.pkl.
#   sbatch jobs/myriad/prepare.sh
#SBATCH --job-name=ppa_prepare
#SBATCH --ntasks=1
#SBATCH --cpus-per-task=4
#SBATCH --mem=48G
#SBATCH --time=03:00:00
#SBATCH --output=logs/%x_%j.out
set -euo pipefail
cd "$SLURM_SUBMIT_DIR"
# shellcheck disable=SC1091
source jobs/myriad/env.sh

python scripts/prepare_wm811k.py --raw data/raw/LSWMD.pkl --out data/processed
python scripts/make_splits.py --data data/processed/wm811k_pad64.npz --out data/splits
python - <<'PY'
import json
r = json.load(open("data/processed/data_report.json"))
print("count mismatches:", r["published_count_mismatches"] or "none")
print("dedup:", {k: v for k, v in r.get("dedup", {}).items() if not k.endswith("examples")})
print("lots:", r["lots"])
PY
