#!/bin/bash
# One-time environment setup on a Myriad login node (myriad-ng, Slurm half).
#   bash jobs/myriad/setup_env.sh
# Creates $VENV with Python 3.12 via uv, independent of the module system.
set -euo pipefail

VENV=${VENV:-$HOME/venvs/ppa}
REPO=$(cd "$(dirname "$0")/../.." && pwd)

if ! command -v uv >/dev/null 2>&1; then
  curl -LsSf https://astral.sh/uv/install.sh | sh
  export PATH="$HOME/.local/bin:$PATH"
fi

uv venv --python 3.12 "$VENV"
# CUDA 12.6 wheels still include kernels for V100 (sm_70) as well as A100 (sm_80);
# newer CUDA 13 wheels dropped Volta, which would break jobs that land on E nodes.
uv pip install --python "$VENV/bin/python" torch torchvision \
  --index-url https://download.pytorch.org/whl/cu126
uv pip install --python "$VENV/bin/python" -e "$REPO[train,dev]"

"$VENV/bin/python" -c "import torch, reliable_adc; print('torch', torch.__version__, 'ok')"
echo "Activate with: source $VENV/bin/activate"
