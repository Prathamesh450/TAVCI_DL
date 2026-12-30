#!/usr/bin/env bash
# Setup for Lightning's free CPU Studio only. This never selects a machine or starts cloud compute.
set -euo pipefail
export CUDA_VISIBLE_DEVICES=""
export EAIC_MODE=baseline
export EAIC_EXECUTION_TARGET=local
python - <<'PY'
import platform
import torch
print(f"Python={platform.python_version()} PyTorch={torch.__version__} CUDA available={torch.cuda.is_available()}")
if torch.cuda.is_available():
    raise SystemExit("A GPU is visible. Stop and select Lightning's free CPU Studio before setup.")
PY
python -m pip install -r requirements/cloud-cpu.txt
python -m pytest -q
