#!/usr/bin/env bash
# Run a command with only nvidia-smi GPU 0 visible to CUDA.
set -euo pipefail

if [[ $# -eq 0 ]]; then
    echo "Usage: bash scripts/run_gpu0.sh COMMAND [ARG ...]" >&2
    exit 2
fi

# Use the UUID so CUDA device ordering cannot select a different physical GPU.
gpu_uuid=$(nvidia-smi -i 0 --query-gpu=uuid --format=csv,noheader)
if [[ "$gpu_uuid" != GPU-* || "$gpu_uuid" == *$'\n'* ]]; then
    echo "Could not identify a single GPU at nvidia-smi index 0." >&2
    exit 1
fi

export CUDA_DEVICE_ORDER=PCI_BUS_ID
export CUDA_VISIBLE_DEVICES="$gpu_uuid"
echo "Using physical GPU 0 ($gpu_uuid), exposed as cuda:0." >&2
exec "$@"
