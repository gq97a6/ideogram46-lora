#!/usr/bin/env bash
set -euo pipefail

# Reproducible setup for Ideogram 4.6 LoRA training on Linux + AMD ROCm (24 GB VRAM).
# Uses standalone Python 3.12 via uv and official PyTorch ROCm wheels so system Python
# updates (e.g. Arch Linux rolling) never break the environment.

DIR="$(cd "$(dirname "${BASH_SOURCE[0]}")" && pwd)"
ROCM_INDEX="${ROCM_INDEX:-https://download.pytorch.org/whl/rocm7.1}"

export PATH="${HOME}/.local/bin:${PATH}"

if ! command -v uv >/dev/null 2>&1; then
    curl -LsSf https://astral.sh/uv/install.sh | sh
fi

cd "${DIR}"

# 1. Clone Hugging Face diffusers and apply the 24 GB cache-offload patch
if [ ! -d "${DIR}/diffusers" ]; then
    git clone --depth 1 https://github.com/huggingface/diffusers.git "${DIR}/diffusers"
fi

if ! git -C "${DIR}/diffusers" apply --reverse --check "${DIR}/patches/diffusers_offload_cache.patch" 2>/dev/null; then
    git -C "${DIR}/diffusers" apply "${DIR}/patches/diffusers_offload_cache.patch"
fi

# 2. Standalone Python 3.12 venv + PyTorch ROCm wheels
uv venv --python 3.12 --clear "${DIR}/.venv"
uv pip install --python "${DIR}/.venv/bin/python" torch torchvision torchaudio --index-url "${ROCM_INDEX}"

# Lock ROCm torch wheels so diffusers requirements cannot overwrite them with CUDA/CPU wheels
uv pip freeze --python "${DIR}/.venv/bin/python" \
    | grep -iE '^(torch|torchvision|torchaudio|triton|pytorch-triton-rocm|triton-rocm)==' \
    > /tmp/ideogram46-rocm-constraints.txt

uv pip install --python "${DIR}/.venv/bin/python" \
    -c /tmp/ideogram46-rocm-constraints.txt \
    -e "${DIR}/diffusers" \
    -r "${DIR}/diffusers/examples/dreambooth/requirements_ideogram4_6.txt" \
    textual
rm -f /tmp/ideogram46-rocm-constraints.txt

# 3. Verify AMD ROCm GPU
ROCR_VISIBLE_DEVICES="${ROCR_VISIBLE_DEVICES:-0}" HIP_VISIBLE_DEVICES="${HIP_VISIBLE_DEVICES:-0}" \
    "${DIR}/.venv/bin/python" -c \
    "import torch, diffusers; assert torch.version.hip; assert torch.cuda.is_available(); print('OK:', torch.__version__, '| HIP', torch.version.hip, '|', torch.cuda.get_device_name(0))"

echo "Setup complete. Copy .env.example to .env (add HF_TOKEN), then run ./train.sh"
