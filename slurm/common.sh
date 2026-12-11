#!/usr/bin/env bash
set -euo pipefail

PROJECT_DIR=${SLURM_SUBMIT_DIR:-$(pwd)}
if [[ -z "${MPT_SCRATCH_DIR:-}" ]]; then
  echo "Set MPT_SCRATCH_DIR to a writable high-capacity cache directory" >&2
  exit 1
fi
SCRATCH_DIR=$MPT_SCRATCH_DIR

module load python/3.12.4
export HF_HOME="$SCRATCH_DIR/hf"
export UV_CACHE_DIR="$SCRATCH_DIR/uv-cache"
export TRITON_CACHE_DIR="$SCRATCH_DIR/triton-cache"
export TORCH_EXTENSIONS_DIR="$SCRATCH_DIR/torch-extensions"
export TOKENIZERS_PARALLELISM=false
export PYTHONUNBUFFERED=1

mkdir -p "$TRITON_CACHE_DIR" "$TORCH_EXTENSIONS_DIR"

cd "$PROJECT_DIR"
mkdir -p artifacts checkpoints logs results

if [[ -z "${SLURM_JOB_ID:-}" ]]; then
  echo "GPU entry points must run inside a Slurm allocation" >&2
  exit 1
fi

visible_gpu_count=$(.venv/bin/python - <<'PY'
import torch
print(torch.cuda.device_count())
PY
)
if [[ "$visible_gpu_count" != "1" ]]; then
  echo "Expected exactly one visible GPU, found $visible_gpu_count" >&2
  exit 1
fi

nvidia-smi --query-gpu=index,name,memory.total,driver_version --format=csv,noheader
.venv/bin/python scripts/capture_environment.py --output "artifacts/environment_job_${SLURM_JOB_ID}.json"

