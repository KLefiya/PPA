#!/bin/bash
# Submit from a clean snapshot with an existing logs/ directory.
#SBATCH --job-name=ppa_preflight
#SBATCH --ntasks=1
#SBATCH --cpus-per-task=4
#SBATCH --mem=16G
#SBATCH --time=00:45:00
#SBATCH --output=logs/%x_%j.out
set -euo pipefail
cd "$SLURM_SUBMIT_DIR"
source jobs/myriad/env.sh
export PYTHONPATH="$PWD/src${PYTHONPATH:+:$PYTHONPATH}"
export OMP_NUM_THREADS=2 OPENBLAS_NUM_THREADS=1 MKL_NUM_THREADS=2
export PYTHONDONTWRITEBYTECODE=1
export TMPDIR="$PWD/runs/tmp_$SLURM_JOB_ID"
mkdir -m 700 "$TMPDIR"
python -c 'from pathlib import Path; import reliable_adc; print(reliable_adc.__file__); assert Path(reliable_adc.__file__).resolve().is_relative_to(Path.cwd() / "src")'
if [[ "${1:-}" == diagnostic ]]; then
    export OMP_NUM_THREADS=1 MKL_NUM_THREADS=1
    python -u scripts/diagnose_lot_errors.py --root "$HOME/PPA" --audit "$2" \
        --repeats "$3" --out "runs/diagnostic_$SLURM_JOB_ID.json"
elif [[ "${1:-}" == transfer ]]; then
    python -u scripts/diagnose_transfer.py --root "$HOME/PPA" --audit "$2" \
        --out "runs/transfer_$SLURM_JOB_ID.json"
elif [[ "${1:-}" == prepare ]]; then
    python -u scripts/prepare_review_folds.py --audit "$2" \
        --data "$HOME/PPA/data/processed/wm811k_pad64.npz" --out "runs/folds_$SLURM_JOB_ID"
elif [[ "${1:-}" == check ]]; then
    ruff check src scripts tests
    ruff format --check src scripts tests
    mypy src/reliable_adc
elif [[ "${1:-}" == regression ]]; then
    python -m pytest -vv -o faulthandler_timeout=45 --durations=5 --tb=short -rfs tests
elif [[ "${1:-}" == audit ]]; then
    python -u scripts/audit_review_inputs.py --root "$HOME/PPA" --out "runs/audit_$SLURM_JOB_ID"
else
    python -m pytest -q tests/test_shift.py tests/test_uncertainty.py tests/test_ensemble.py \
        tests/test_cnn.py tests/test_evaluate_uncertainty.py tests/test_splits.py \
        tests/test_sem_shift_response.py tests/test_sem_reliability.py tests/test_lot_diagnostic.py
fi
