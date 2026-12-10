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
# env.sh also activates an existing venv; step out so python3 is the module's.
if type deactivate >/dev/null 2>&1; then deactivate; fi
python3 --version

# Reuse an existing venv only if it was built on this module's interpreter and has
# pip; otherwise (e.g. an older uv-built venv) rebuild it from scratch.
BASE_HOME=$(dirname "$(command -v python3)")
if [ -f "$VENV/pyvenv.cfg" ]; then
  if ! grep -qx "home = $BASE_HOME" "$VENV/pyvenv.cfg" || [ ! -x "$VENV/bin/pip" ]; then
    echo "Rebuilding $VENV: it was not created from $BASE_HOME/python3"
    rm -rf "$VENV"
  fi
fi
if [ ! -f "$VENV/pyvenv.cfg" ]; then
  python3 -m venv "$VENV"
fi
PY="$VENV/bin/python"   # always the venv's interpreter and pip, never a global one

"$PY" -m pip install --no-cache-dir --upgrade pip
# CUDA 12.6 wheels still include kernels for V100 (sm_70) as well as A100 (sm_80);
# CUDA 13 wheels dropped Volta, which would break jobs that land on E nodes.
"$PY" -m pip install --no-cache-dir torch torchvision \
  --index-url https://download.pytorch.org/whl/cu126
"$PY" -m pip install --no-cache-dir -e "$REPO[train,dev]"

"$PY" -c "import torch, reliable_adc; print('torch', torch.__version__, 'ok')"
echo "Jobs activate this environment through jobs/myriad/env.sh."
