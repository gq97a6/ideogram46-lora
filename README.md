# ideogram46-lora

Minimal, reproducible **Ideogram 4.6 dev** LoRA training and inference setup for **Linux + AMD ROCm (24 GB VRAM)** — tested on Arch Linux with an AMD Radeon RX 7900 XTX (`<2 s/it` in native `bf16`).

Uses the official Hugging Face `diffusers` DreamBooth LoRA trainer (`train_dreambooth_lora_ideogram4_6.py`) and `infer_lora.py` from `ideogram-oss/ideogram4.6`, with no Docker, Web UI, or custom NVIDIA-only kernels.

## Requirements

- **OS:** Linux (tested on Arch Linux) with mainline `amdgpu`/`kfd` kernel driver (`/dev/kfd` and `/dev/dri` accessible to your user via `video`/`render` groups)
- **GPU:** 24 GB AMD ROCm-supported GPU (tested on RX 7900 XTX / RDNA 3)
- **Host tools:** `git`, `curl`, `bash` (no host `rocm-*` packages or specific system Python needed — `setup.sh` installs a self-contained Python 3.12 via `uv` and official PyTorch ROCm 7.1 wheels)
- **Hugging Face access:** Accepted license + `HF_TOKEN` for gated [`ideogram-ai/Ideogram-4.6-dev`](https://huggingface.co/ideogram-ai/Ideogram-4.6-dev)

## Quickstart

```bash
# 1. Install standalone Python 3.12, PyTorch ROCm 7.1, and patched diffusers
./setup.sh

# 2. Add your Hugging Face token
cp .env.example .env
# edit .env and set HF_TOKEN=hf_...

# 3. Train on the bundled 5-image example dataset (examples/sks-dog)
./train.sh
```

Checkpoints save every 250 steps to `output/ideogram46-sks-dog/`.

## Generate with your trained LoRA

```bash
./infer.sh \
  --lora ./output/ideogram46-sks-dog \
  --prompt '{"high_level_description":"A photo of sks_dog on a sunny beach wearing sunglasses"}' \
  --width 768 --height 768 \
  --num-steps 12 --guidance-scale 1 \
  --output dog_test.png
```

## Customizing Training

Override any setting via environment variables:

```bash
DATA_DIR=/path/to/your_dataset \
OUTPUT_DIR=./output/my-lora \
RESOLUTION=512 \
MAX_SEQUENCE_LENGTH=256 \
MAX_TRAIN_STEPS=500 \
RANK=16 \
LR=1e-4 \
./train.sh
```

Your dataset folder should follow the Hugging Face `imagefolder` layout: images plus a `metadata.jsonl` with `{"file_name": "...", "text": "..."}` per row (see `examples/sks-dog/metadata.jsonl`).

## What's Inside

- `setup.sh` — Creates `.venv` (standalone Python 3.12 + PyTorch ROCm 7.1), clones `diffusers`, applies `patches/diffusers_offload_cache.patch`, and verifies GPU detection.
- `train.sh` — Single-GPU 24 GB `bf16` training launcher.
- `infer.sh` / `infer_lora.py` — LoRA inference with `enable_model_cpu_offload()` so it fits in 24 GB VRAM.
- `patches/diffusers_offload_cache.patch` — Offloads the 18.6 GB transformer to CPU while caching latents/text embeddings so it doesn't collide with the 16 GB Qwen3-VL text encoder on 24 GB GPUs.
- `examples/sks-dog/` — Public 5-image `diffusers/dog-example` dataset with Ideogram JSON captions (`metadata.jsonl`).
