# ideogram46-lora

Minimal, reproducible **Ideogram 4.6 dev** LoRA training, ComfyUI export, and evaluation toolkit for **Linux + AMD ROCm (24 GB VRAM)** — tested on Arch Linux with an AMD Radeon RX 7900 XTX (`<2 s/it` in native `bf16`).

Uses the official Hugging Face `diffusers` DreamBooth LoRA trainer (`train_dreambooth_lora_ideogram4_6.py`) and `infer_lora.py` from `ideogram-oss/ideogram4.6`, with no Docker, Web UI, or custom NVIDIA-only kernels.

![ideogram46-lora interactive TUI](assets/screenshot.png)

## Requirements

- **OS:** Linux (tested on Arch Linux) with mainline `amdgpu`/`kfd` kernel driver (`/dev/kfd` and `/dev/dri` accessible via `video`/`render` groups)
- **GPU:** 24 GB AMD ROCm-supported GPU (tested on RX 7900 XTX / RDNA 3)
- **RAM & disk:** ≥32 GB system RAM (for CPU offloading) and ~40 GB free disk space for cached model weights
- **Host tools:** `git`, `curl`, `bash` (no host `rocm-*` packages or specific system Python needed — `setup.sh` installs standalone Python 3.12 via `uv` and official PyTorch ROCm 7.1 wheels)
- **Hugging Face access:** Accepted license + `HF_TOKEN` for gated [`ideogram-ai/Ideogram-4.6-dev`](https://huggingface.co/ideogram-ai/Ideogram-4.6-dev)

## Quickstart

```bash
# 1. Install standalone Python 3.12, PyTorch ROCm 7.1, patched diffusers, and TUI
./setup.sh

# 2. Add your Hugging Face token
cp .env.example .env
# edit .env and set HF_TOKEN=hf_...

# 3. Launch the interactive TUI
./cli.sh
```

`./cli.sh` opens an arrow-key terminal UI (`Textual`) backed by a single gitignored `config.json` (auto-created from `config.example.json`).

## Interactive CLI (`./cli.sh`)

**Controls:** `↑`/`↓` to navigate sidebar or form fields • `Enter` to enter a form • type directly to edit (saved live to `config.json`) • `Esc` to return to sidebar • `Ctrl+R` (or **Run**) to execute in your terminal • `Ctrl+C` to quit.

| Tab | What it's for | How it works |
| :--- | :--- | :--- |
| **Train LoRA** | Train an Ideogram 4.6 LoRA in native `bf16` | Prefills all paths and training params from `config.json` and runs `scripts/train.sh`. |
| **Auto-Caption** | Generate captions when images have no `.txt` files | Sends each image to a local OpenAI-compatible Vision LLM (e.g. LM Studio at `http://localhost:1234/v1`), writes resumable `.txt` files (Ideogram JSON or plain text), and optionally runs `make_metadata.py`. |
| **Build metadata.jsonl** | Prepare a folder with `.txt` captions for training | Converts image + `.txt` pairs into Hugging Face `metadata.jsonl` and moves `.txt` files into `.txt_backup/` so `datasets` loads the folder as `imagefolder`. |
| **Export to ComfyUI** | Make trained checkpoints usable in ComfyUI | Batch-converts all `checkpoint-N` and final LoRAs from Diffusers keys to ComfyUI's fused-QKV format as `<prefix>-<step>.safetensors` in your ComfyUI `models/loras/` folder. |
| **Bucket ComfyUI PNGs** | Organize & compare ComfyUI test outputs | Reads embedded ComfyUI PNG metadata (no pixel inspection) and copies/moves/symlinks images into nested folders by 1–4 params (`lora,strength,steps,seed`, etc.), with an optional labeled 2-param `grid.png`. |
| **ComfyUI Matrix** | Sweep checkpoints, strengths, seeds & prompts automatically | Takes an exported ComfyUI API workflow (`File → Export (API)`), auto-detects the LoRA, seed, and prompt nodes, and queues every `loras × strengths × seeds × prompts` combination to ComfyUI's `/prompt` API (supports **Dry run**). |
| **Test Inference** | Quick standalone test outside ComfyUI | Runs `scripts/infer.sh` with CPU offloading to generate a test PNG from any checkpoint or final LoRA. |
| **All Settings** | Edit all project paths and defaults in one place | Scrollable form for every key in `config.json`. |
| **Run Setup** | Install or rebuild the environment | Executes `./setup.sh` (`.venv`, PyTorch ROCm 7.1, patched `diffusers`, `textual`). |
| **Troubleshooting** | Quick reference inside the terminal | Scrollable Q&A covering distillation/training adapter, ComfyUI key format, checkpoint selection, target modules, and ROCm 7.1 guardrails. |

## Direct Script Usage (Non-Interactive)

Every tool in `scripts/` can also be run directly:

```bash
# Auto-caption a dataset with a local OpenAI-compatible VLM (e.g. LM Studio)
./scripts/auto_caption.py /path/to/dataset --make-metadata

# Convert existing .txt captions to Hugging Face metadata.jsonl (moves .txt to .txt_backup/)
./scripts/make_metadata.py /path/to/dataset

# Train LoRA (override any setting via env vars)
DATA_DIR=./examples/sks-dog OUTPUT_DIR=./output/sks-dog MAX_TRAIN_STEPS=500 ./scripts/train.sh

# Batch-convert all checkpoints to ComfyUI fused-QKV format (<prefix>-<step>.safetensors)
./scripts/export_to_comfy.sh ./output/sks-dog /path/to/ComfyUI/models/loras sks-dog

# Queue a crossed matrix (loras x strengths x seeds x prompts) to ComfyUI's API
./scripts/comfy_matrix.py ./comfy-workflows/ideogram46-api.json \
  --loras "sks-dog-250.safetensors,sks-dog-500.safetensors" \
  --strengths "0.7,1.0,1.3" \
  --seeds "741928365,209384716,883412059" \
  --prompts-file ./examples/prompts.txt

# Bucket ComfyUI PNGs by 1-4 embedded metadata params (+ optional 2-param X/Y grid.png)
.venv/bin/python ./scripts/bucket_comfy_images.py /path/to/comfy_outputs --params lora,strength --grid

# Test a checkpoint or final LoRA directly with diffusers
./scripts/infer.sh \
  --lora ./output/sks-dog \
  --prompt '{"high_level_description":"A photo of sks_dog on a sunny beach wearing sunglasses"}' \
  --width 768 --height 768 --num-steps 12 --guidance-scale 1 --output dog_test.png
```

To view training loss in TensorBoard:
```bash
.venv/bin/tensorboard --logdir ./output/sks-dog/logs
```

## Tuning & Trade-offs (24 GB VRAM)

Defaults are tuned for `<2 s/it` in native `bf16` without hitting 24 GB VRAM allocator stalls:

| Setting | Default | Impact on Speed / VRAM | When to Change |
| :--- | :--- | :--- | :--- |
| `RESOLUTION` | `512` | Higher resolution increases activation VRAM quadratically and slows each step. | Keep `512` for fast subject LoRAs (you can still generate at `768`/`1024`). Raise to `768` for sharper fine details (avoid upscaling blurry source images). |
| `LORA_LAYERS` | `to_q,to_k,to_v,to_out.0` | Attention-only keeps trainable params and memory low. Adding MLP (`w1,w2,w3`) + `adaln_modulation` roughly doubles LoRA memory and slows training. | **Attention-only** is enough for subjects, characters, objects, and light styles. Add `w1,w2,w3` for heavy whole-image styles or broader concepts. |
| `MAX_SEQUENCE_LENGTH` | `256` | Controls text-token padding length (~180–200 words). `2048` wastes attention compute and slows steps ~3×. | Bump to `384`–`512` if captions exceed 256 tokens (caching fails immediately before step 1 if too short). |
| `RANK` | `16` | Higher rank = more capacity, slightly more VRAM and larger `.safetensors`. | `8`–`16` for single subjects; `32`–`64` for broader concepts or heavy styles. |
| `TRAINING_ADAPTER` | `ostris/.../ideogram46_training_adapter_v1.safetensors` | Negligible cost; temporarily reverses Ideogram 4.6's 12-step distillation during training (not saved into your LoRA). | Keep enabled at `LR=1e-4` to prevent CGI/watercolor artifacts. Set `TRAINING_ADAPTER=` only with a very low LR (`~1e-5`). |

**Model cache (`HF_HOME`):** `train.sh` and `infer.sh` pull `ideogram-ai/Ideogram-4.6-dev` once into `$HF_HOME/hub/` (default `~/.cache/huggingface/hub/`) and reuse the cache on subsequent runs. Set `HF Home` in `./cli.sh` (or `HF_HOME=/path` in `.env` / environment) to change where Hugging Face stores models.

## Project Structure

```text
ideogram46-lora/
├── cli.sh                          # Main entry point (arrow-key TUI)
├── setup.sh                        # Reproducible ROCm 7.1 + diffusers installer
├── config.example.json             # Template for unified config.json
├── .env.example                    # Template for HF_TOKEN
├── scripts/
│   ├── cli.py                      # Textual TUI + Troubleshooting Q&A
│   ├── train.sh                    # Native bf16 single-GPU training launcher
│   ├── infer.sh / infer_lora.py    # LoRA inference with CPU offloading
│   ├── auto_caption.py             # Local OpenAI-compatible VLM auto-captioner
│   ├── make_metadata.py            # .txt -> HF metadata.jsonl converter
│   ├── convert_to_comfy.py         # Bit-exact Diffusers -> ComfyUI QKV converter
│   ├── export_to_comfy.sh / .py    # Batch checkpoint exporter for ComfyUI
│   ├── comfy_matrix.py             # Crossed matrix queue runner for ComfyUI API
│   └── bucket_comfy_images.py      # Metadata-based PNG bucketer + X/Y grid
├── comfy-workflows/
│   ├── ideogram46-api.json         # API workflow for ComfyUI Matrix
│   └── ideogram46.json             # ComfyUI UI workflow
├── examples/
│   ├── prompts.txt                 # Default matrix test prompts
│   └── sks-dog/                    # Bundled 5-image example dataset + metadata.jsonl
└── patches/
    └── diffusers_offload_cache.patch
```
