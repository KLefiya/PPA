#!/bin/bash
# One-time environment setup on a Myriad login node (myriad-ng, Slurm half).
#   bash jobs/myriad/setup_env.sh
#
# Follows UCL's "Installing Software" guidance: load the centrally provided Python
# module, create a virtualenv on top of it and pip-install into that. The stack has
# no torchvision, scikit-learn, scikit-image or lightgbm modules, so those come from
# pip as well. --no-cache-dir keeps pip's cache out of the home directory.
# Override the module names with PPA_STACK_MODULES / PPA_PYTHON_MODULE if they change.
set -euo pipefail

REPO=$(cd "$(dirname "$0")/../.." && pwd)
VENV=${VENV:-$HOME/venvs/ppa}

# shellcheck disable=SC1091
source "$REPO/jobs/myriad/env.sh"
python3 --version

if [ ! -f "$VENV/bin/activate" ]; then
  python3 -m venv "$VENV"
fi
# shellcheck disable=SC1091
source "$VENV/bin/activate"

pip install --no-cache-dir --upgrade pip
# CUDA 12.6 wheels still include kernels for V100 (sm_70) as well as A100 (sm_80);
# CUDA 13 wheels dropped Volta, which would break jobs that land on E nodes.
pip install --no-cache-dir torch torchvision --index-url https://download.pytorch.org/whl/cu126
pip install --no-cache-dir -e "$REPO[train,dev]"

python -c "import torch, reliable_adc; print('torch', torch.__version__, 'ok')"
echo "Jobs activate this environment through jobs/myriad/env.sh."
