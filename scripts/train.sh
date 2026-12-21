#!/usr/bin/env bash
set -euo pipefail

DIR="$(cd "$(dirname "${BASH_SOURCE[0]}")/.." && pwd)"
export PATH="${DIR}/.venv/bin:${PATH}"

# Pin discrete AMD GPU (index 0) and avoid ROCm 7.1 KFD page faults from expandable_segments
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

TRAINING_ADAPTER="${TRAINING_ADAPTER-ostris/ideogram_4_training_adapter/ideogram46_training_adapter_v1.safetensors}"
DATA_DIR="${DATA_DIR:-${DIR}/examples/sks-dog}"
OUTPUT_DIR="${OUTPUT_DIR:-${DIR}/output/ideogram46-sks-dog}"
INSTANCE_PROMPT="${INSTANCE_PROMPT:-a photo of sks_dog}"
RESOLUTION="${RESOLUTION:-512}"
MAX_SEQUENCE_LENGTH="${MAX_SEQUENCE_LENGTH:-256}"
MAX_TRAIN_STEPS="${MAX_TRAIN_STEPS:-500}"
CHECKPOINTING_STEPS="${CHECKPOINTING_STEPS:-250}"
RANK="${RANK:-16}"
LR="${LR:-1e-4}"
LORA_LAYERS="${LORA_LAYERS:-to_q,to_k,to_v,to_out.0}"
RESUME_FROM_CHECKPOINT="${RESUME_FROM_CHECKPOINT:-}"

ADAPTER_FLAGS=()
if [ -n "${TRAINING_ADAPTER}" ]; then
    ADAPTER_FLAGS=(--training_adapter_path="${TRAINING_ADAPTER}")
fi

RESUME_FLAGS=()
if [ -n "${RESUME_FROM_CHECKPOINT}" ]; then
    RESUME_FLAGS=(--resume_from_checkpoint="${RESUME_FROM_CHECKPOINT}")
fi

exec accelerate launch \
  --num_processes=1 \
  --num_machines=1 \
  --mixed_precision=bf16 \
  --dynamo_backend=no \
  "${DIR}/diffusers/examples/dreambooth/train_dreambooth_lora_ideogram4_6.py" \
  --pretrained_model_name_or_path="${MODEL_NAME}" \
  ${ADAPTER_FLAGS[@]+"${ADAPTER_FLAGS[@]}"} \
  ${RESUME_FLAGS[@]+"${RESUME_FLAGS[@]}"} \
  --dataset_name="${DATA_DIR}" \
  --caption_column=text \
  --instance_prompt="${INSTANCE_PROMPT}" \
  --output_dir="${OUTPUT_DIR}" \
  --resolution="${RESOLUTION}" \
  --max_sequence_length="${MAX_SEQUENCE_LENGTH}" \
  --train_batch_size=1 \
  --gradient_accumulation_steps=1 \
  --rank="${RANK}" \
  --lora_alpha="${RANK}" \
  --lora_layers="${LORA_LAYERS}" \
  --learning_rate="${LR}" \
  --adam_weight_decay=1e-4 \
  --lr_scheduler=constant \
  --lr_warmup_steps=0 \
  --weighting_scheme=none \
  --caption_dropout_prob=0.05 \
  --max_train_steps="${MAX_TRAIN_STEPS}" \
  --checkpointing_steps="${CHECKPOINTING_STEPS}" \
  --use_8bit_adam \
  --fp32_trainable_params \
  --mixed_precision=bf16 \
  --disable_training_autocast \
  --gradient_checkpointing \
  --cache_latents \
  --offload \
  --seed=42 \
  --report_to=tensorboard
