#!/usr/bin/env bash
set -euo pipefail

DIR="$(cd "$(dirname "${BASH_SOURCE[0]}")/.." && pwd)"
export PATH="${DIR}/.venv/bin:${PATH}"

export ROCR_VISIBLE_DEVICES="${ROCR_VISIBLE_DEVICES:-0}"
export HIP_VISIBLE_DEVICES="${HIP_VISIBLE_DEVICES:-0}"
unset PYTORCH_HIP_ALLOC_CONF PYTORCH_CUDA_ALLOC_CONF

if [ -f "${DIR}/.env" ]; then
    set -a
    # shellcheck disable=SC1091
    source "${DIR}/.env"
    set +a
fi

DEFAULT_MODEL="ideogram-ai/Ideogram-4.6-dev"
if [ -d "${DIR}/local_model" ]; then
    DEFAULT_MODEL="${DIR}/local_model"
fi

exec python "${DIR}/scripts/infer_lora.py" --model "${MODEL_NAME:-${DEFAULT_MODEL}}" "$@"
