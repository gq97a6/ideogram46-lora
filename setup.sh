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

# 4. Ensure Hugging Face token is configured for gated ideogram-ai/Ideogram-4.6-dev
HF_TOKEN_FILE="${HF_HOME:-${HOME}/.cache/huggingface}/token"
HAS_HF_TOKEN=0
if [ -d "${DIR}/local_model" ] || [ -n "${HF_TOKEN:-}" ] || [ -n "${HUGGING_FACE_HUB_TOKEN:-}" ] || [ -s "${HF_TOKEN_FILE}" ]; then
    HAS_HF_TOKEN=1
elif [ -f "${DIR}/.env" ] && grep -Eq '^[[:space:]]*(export[[:space:]]+)?HF_TOKEN=["'\'']?[^[:space:]"'\''#]+' "${DIR}/.env"; then
    HAS_HF_TOKEN=1
fi

if [ "${HAS_HF_TOKEN}" -eq 0 ]; then
    echo ""
    echo "ideogram-ai/Ideogram-4.6-dev is a gated Hugging Face model."
    echo "  1. Accept the license: https://huggingface.co/ideogram-ai/Ideogram-4.6-dev"
    echo "  2. Create a read token: https://huggingface.co/settings/tokens"
    if [ -t 0 ]; then
        read -r -s -p "Paste your HF_TOKEN (hf_...) or press Enter to skip: " INPUT_HF_TOKEN
        echo ""
        if [ -n "${INPUT_HF_TOKEN}" ]; then
            if [ -f "${DIR}/.env" ]; then
                grep -vE '^[[:space:]]*(export[[:space:]]+)?HF_TOKEN=' "${DIR}/.env" > "${DIR}/.env.tmp" || true
                printf 'HF_TOKEN=%s\n' "${INPUT_HF_TOKEN}" >> "${DIR}/.env.tmp"
                mv "${DIR}/.env.tmp" "${DIR}/.env"
            else
                printf 'HF_TOKEN=%s\n' "${INPUT_HF_TOKEN}" > "${DIR}/.env"
            fi
            chmod 600 "${DIR}/.env"
            echo "Saved HF_TOKEN to ${DIR}/.env"
        else
            echo "Skipped. Set HF_TOKEN in .env or in the 'HF Token (.env)' field inside ./cli.sh before training."
        fi
    else
        echo "Set HF_TOKEN in ${DIR}/.env (cp .env.example .env) or inside ./cli.sh before training."
    fi
fi

echo ""
echo "Setup complete. Run ./cli.sh to launch the interactive TUI."
