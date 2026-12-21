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

MODEL_NAME="${MODEL_NAME:-${DEFAULT_MODEL}}"
HF_TOKEN_FILE="${HF_HOME:-${HOME}/.cache/huggingface}/token"
if [ ! -d "${MODEL_NAME}" ] && [ "${HF_HUB_OFFLINE:-0}" != "1" ]; then
    if [ -z "${HF_TOKEN:-}" ] && [ -z "${HUGGING_FACE_HUB_TOKEN:-}" ] && [ ! -s "${HF_TOKEN_FILE}" ]; then
        cat >&2 <<EOF
ERROR: Hugging Face token not found (required for gated repo '${MODEL_NAME}').

To fix this:
  1. Accept the model license: https://huggingface.co/ideogram-ai/Ideogram-4.6-dev
  2. Create a read token:      https://huggingface.co/settings/tokens
  3. Set HF_TOKEN in ./cli.sh ("HF Token (.env)" field), add HF_TOKEN=hf_... to ${DIR}/.env,
     or run: ${DIR}/.venv/bin/hf auth login

(Or place a local copy in ${DIR}/local_model or set MODEL_NAME=/path/to/local_model.)
EOF
        exit 1
    fi
fi

exec python "${DIR}/scripts/infer_lora.py" --model "${MODEL_NAME}" "$@"
