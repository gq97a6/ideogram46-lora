# ideogram46-lora

Minimal, reproducible **Ideogram 4.6 dev** LoRA training and inference setup for **Linux + AMD ROCm (24 GB VRAM)** — tested on Arch Linux with an AMD Radeon RX 7900 XTX (`<2 s/it` in native `bf16`).

Uses the official Hugging Face `diffusers` DreamBooth LoRA trainer (`train_dreambooth_lora_ideogram4_6.py`) and `infer_lora.py` from `ideogram-oss/ideogram4.6`, with no Docker, Web UI, or custom NVIDIA-only kernels.

## Requirements

- **OS:** Linux (tested on Arch Linux) with mainline `amdgpu`/`kfd` kernel driver (`/dev/kfd` and `/dev/dri` accessible to your user via `video`/`render` groups)
- **GPU:** 24 GB AMD ROCm-supported GPU (tested on RX 7900 XTX / RDNA 3)
- **RAM & disk:** ≥32 GB system RAM (for CPU offloading during caching/inference) and ~40 GB free disk space for the cached model weights
- **Host tools:** `git`, `curl`, `bash` (no host `rocm-*` packages or specific system Python needed — `setup.sh` installs a self-contained Python 3.12 via `uv` and official PyTorch ROCm 7.1 wheels)
- **Hugging Face access:** Accepted license + `HF_TOKEN` for gated [`ideogram-ai/Ideogram-4.6-dev`](https://huggingface.co/ideogram-ai/Ideogram-4.6-dev)

## Quickstart

```bash
# 1. Install standalone Python 3.12, PyTorch ROCm 7.1, and patched diffusers
./setup.sh

# 2. Add your Hugging Face token
cp .env.example .env
# edit .env and set HF_TOKEN=hf_...

# 3. Launch the interactive CLI (all tools + single config.json)
./cli.sh
```

`./cli.sh` opens an arrow-key terminal UI (`Textual`) backed by a single gitignored `config.json` (auto-created from `config.example.json`). Navigate tools and form fields with `↑`/`↓` or `Tab`, edit any field inline (changes save live to `config.json` on disk), and press `Ctrl+R` (or click **Run**) to execute.

### Direct Script Usage (Non-Interactive)

You can also run the bundled example directly without the menu:

```bash
./train.sh
```

Checkpoints save every 250 steps to `output/ideogram46-sks-dog/`. To view the loss curve in TensorBoard:

```bash
.venv/bin/tensorboard --logdir ./output/ideogram46-sks-dog/logs
```

## Generate with your trained LoRA

Test the final LoRA or any intermediate checkpoint (e.g. `checkpoint-250`) using `./infer.sh`:

```bash
# Final output
./infer.sh \
  --lora ./output/ideogram46-sks-dog \
  --prompt '{"high_level_description":"A photo of sks_dog on a sunny beach wearing sunglasses"}' \
  --width 768 --height 768 \
  --num-steps 12 --guidance-scale 1 \
  --output dog_test.png

# Intermediate checkpoint (e.g. step 250)
./infer.sh \
  --lora ./output/ideogram46-sks-dog/checkpoint-250 \
  --prompt '{"high_level_description":"A photo of sks_dog on a sunny beach wearing sunglasses"}' \
  --width 768 --height 768 \
  --num-steps 12 --guidance-scale 1 \
  --output dog_step250.png
```

## Using the LoRA in ComfyUI

ComfyUI's Ideogram 4.6 loader expects `diffusion_model.layers.*.attention.{qkv,o}` keys (fused `qkv`), while `diffusers` saves `transformer.layers.*.attention.{to_q,to_k,to_v,to_out.0}`.

Convert and export **all checkpoints** from a run directly into your ComfyUI `models/loras/` folder with a prefix (e.g. `dogs-250.safetensors`, `dogs-500.safetensors`, `dogs-final.safetensors`):

```bash
./export_to_comfy.sh ./output/ideogram46-sks-dog /path/to/ComfyUI/models/loras dogs
# optional: add --delete-source to remove source .safetensors after converting, or --no-final
```

Or convert a single file with `convert_to_comfy.py`:

```bash
.venv/bin/python convert_to_comfy.py \
  ./output/ideogram46-sks-dog/pytorch_lora_weights.safetensors \
  ./output/ideogram46-sks-dog/ideogram46_sks_dog_comfy.safetensors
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

If you have `.txt` caption files next to your images, generate `metadata.jsonl` with:

```bash
./make_metadata.py /path/to/your_dataset
# optional: prepend a trigger word or fail on missing .txt files
./make_metadata.py /path/to/your_dataset --prefix "sks_subject, " --strict
```

`make_metadata.py` automatically moves the `.txt` files into `.txt_backup/` inside the dataset folder (otherwise Hugging Face `datasets` misdetects folders containing `.txt` files as text-only instead of `imagefolder`).

If your images don't have captions yet, auto-caption them with any local OpenAI-compatible Vision LLM endpoint (e.g. LM Studio on `http://localhost:1234/v1` or Ollama on `http://localhost:11434/v1`):

```bash
# Generates Ideogram 4.6 JSON captions (.txt) and builds metadata.jsonl automatically
./auto_caption.py /path/to/your_dataset --make-metadata

# Optional: specify trigger word, plain text format, custom endpoint/model
./auto_caption.py /path/to/your_dataset --trigger sks_dog --format json --url http://localhost:1234/v1 --make-metadata
```

## Tuning & Trade-offs (24 GB VRAM)

Defaults in `train.sh` are tuned for `<2 s/it` in native `bf16` without hitting 24 GB VRAM allocator stalls:

| Setting | Default | Impact on Speed / VRAM | When to Change |
| :--- | :--- | :--- | :--- |
| `RESOLUTION` | `512` | Higher resolution increases activation VRAM quadratically and slows each step. | Keep `512` for fast subject LoRAs (you can still generate at `768`/`1024`). Raise to `768` only if fine details/text are too small at 512px. |
| `LORA_LAYERS` | `to_q,to_k,to_v,to_out.0` | Attention-only layers keep trainable params and backward memory low. Adding MLP (`w1,w2,w3`) + `adaln_modulation` roughly doubles LoRA memory and slows training (`~2–3×` slower near 24 GB). | **Attention-only** is enough for subjects, characters, objects, and light styles. Add `w1,w2,w3` (or `w1,w2,w3,adaln_modulation`) if doing a heavy whole-image style overhaul or if samples still miss texture/style detail after raising `RANK`. |
| `MAX_SEQUENCE_LENGTH` | `256` | Controls text-token padding length. `2048` wastes attention compute and VRAM on short captions (`~6 s/it` vs `<2 s/it`). | Increase to `512`–`2048` if your captions are long multi-paragraph JSON schemas or if training image-to-image with reference tokens. |
| `RANK` | `16` | Higher rank = more capacity, slightly more VRAM and larger `.safetensors` output. | `8`–`16` for single subjects/concepts; `32`–`64` for complex styles or multi-concept datasets. |
| `TRAINING_ADAPTER` | `ostris/.../ideogram46_training_adapter_v1.safetensors` | Negligible VRAM/speed cost; temporarily reverses Ideogram 4.6's 12-step distillation during training (not saved into your LoRA). | Keep enabled for `LR=1e-4` to avoid CGI/watercolor artifacts. Set `TRAINING_ADAPTER=` (empty) only if training with a very low LR (`~1e-5`). |

**Target modules explained:**
- **Attention (`to_q,to_k,to_v,to_out.0`):** Controls how prompts bind to visual features (subject identity, faces, objects, poses, composition). Sufficient for most subject/character LoRAs.
- **MLP (`w1,w2,w3`) + Conditioning (`adaln_modulation`):** Controls broader textures, brushwork, lighting, and global style shifts. Add these if doing a heavy whole-image style overhaul or if samples still miss fine texture/style detail after raising `RANK`.

**Model loading (`MODEL_NAME` / `local_model/`):** By default, `train.sh` and `infer.sh` load from `./local_model` if that directory exists (e.g. a local path or symlinked HF cache), and otherwise load `ideogram-ai/Ideogram-4.6-dev` from Hugging Face (cached automatically in `~/.cache/huggingface/hub/`). Override with `MODEL_NAME=/path/or/repo`.

## What's Inside

- `cli.sh` / `cli.py` — Interactive form-driven CLI for all tools (auto-caption, metadata, train, ComfyUI export, inference, and editing `config.json`).
- `config.example.json` — Template for `config.json` (single file holding all project paths, training settings, VLM endpoint, and export prefix).
- `setup.sh` — Creates `.venv` (standalone Python 3.12 + PyTorch ROCm 7.1), clones `diffusers`, applies `patches/diffusers_offload_cache.patch`, and verifies GPU detection.
- `train.sh` — Single-GPU 24 GB `bf16` training launcher.
- `infer.sh` / `infer_lora.py` — LoRA inference with `enable_model_cpu_offload()` so it fits in 24 GB VRAM.
- `make_metadata.py` — Converts image + `.txt` sidecar captions into Hugging Face `metadata.jsonl`.
- `auto_caption.py` — Auto-captions images via a local OpenAI-compatible Vision LLM endpoint (LM Studio / Ollama / llama.cpp) into Ideogram JSON or plain text.
- `export_to_comfy.sh` / `export_to_comfy.py` — Batch-converts all checkpoints into ComfyUI LoRAs (`<prefix>-<step>.safetensors`).
- `bucket_comfy_images.py` — Reads ComfyUI PNG metadata and buckets images by 1–4 params (`lora,strength,steps,seed`, etc.) with optional `--grid` X/Y comparison image.
- `comfy_matrix.py` — Queues a crossed matrix (`loras × strengths × seeds × prompts`) to a running ComfyUI server from an exported `workflow_api.json`.
- `patches/diffusers_offload_cache.patch` — Offloads the 18.6 GB transformer to CPU while caching latents/text embeddings so it doesn't collide with the 16 GB Qwen3-VL text encoder on 24 GB GPUs.
- `examples/sks-dog/` — Public 5-image `diffusers/dog-example` dataset with Ideogram JSON captions (`metadata.jsonl`).
