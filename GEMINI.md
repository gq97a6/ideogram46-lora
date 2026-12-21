# ideogram46-lora (Project Guide)

Self-contained, reproducible **Ideogram 4.6 dev** LoRA training, ComfyUI export, and evaluation toolkit for Linux + AMD ROCm (24 GB VRAM, e.g. RX 7900 XTX), built on official Hugging Face `diffusers`.

## Layout

- `cli.sh` / `scripts/cli.py` — Arrow-key Textual TUI (neutral gray/black + `#FF8F00` accent, `Ctrl+C` quit, `Ctrl+R` run, built-in Troubleshooting Q&A). Edits gitignored `config.json` live on disk (including a single `hf_home` / `HF_HOME` cache path field); manages gated Hugging Face `HF_TOKEN` via a masked `HF Token (.env)` field (saved to `.env` `0600`, never `config.json`) with preflight auth checks before `train`/`infer`.
- `setup.sh` — Installs `uv`, standalone Python 3.12 `.venv`, PyTorch `rocm7.1` wheels (pinned via constraints), editable `diffusers` + `patches/diffusers_offload_cache.patch`, and `textual`; prompts interactively to save `HF_TOKEN` to `.env` if no HF auth is present.
- `scripts/train.sh` — Native `bf16` single-GPU training (`<2 s/it` at `512px`, `max_sequence_length=256`, attention LoRA layers, de-distillation training adapter enabled by default, `--dynamo_backend=no`, and fail-fast HF auth preflight check).
- `scripts/infer.sh` / `scripts/infer_lora.py` — Inference with `enable_model_cpu_offload()` for 24 GB VRAM and fail-fast HF auth preflight check.
- `scripts/auto_caption.py` — Local OpenAI-compatible VLM auto-captioner (defaults to LM Studio `http://localhost:1234/v1`).
- `scripts/make_metadata.py` — Converts image + `.txt` captions into `metadata.jsonl` and moves `.txt` to `.txt_backup/`.
- `scripts/convert_to_comfy.py` / `scripts/export_to_comfy.{sh,py}` — Bit-exact Diffusers -> ComfyUI LoRA converter (block-diagonal fused `qkv`, `transformer.` -> `diffusion_model.`, `to_out.0` -> `o`).
- `scripts/comfy_matrix.py` — Queues `loras × strengths × seeds × prompts` to ComfyUI `/prompt` API; auto-detects LoRA, seed, and prompt nodes (including wired `Text (Multiline)`).
- `scripts/bucket_comfy_images.py` — Reads ComfyUI PNG `prompt` metadata and buckets outputs by 1–4 params (+ optional 2-param `--grid`).
- `comfy-workflows/` — Ready-to-use `ideogram46-api.json` (API) and `ideogram46.json` (UI).
- `examples/` — `prompts.txt` + public 5-image `sks-dog/` dataset.

## Critical ROCm 7.1 / 24 GB Guardrails

1. **Never set `PYTORCH_HIP_ALLOC_CONF=expandable_segments:True`** on ROCm 7.1 — triggers KFD `Page not present` faults during offloading (`scripts/train.sh` and `scripts/infer.sh` unset it).
2. **Keep `--disable_training_autocast` and `--fp32_trainable_params`** — required by Ideogram 4.6 dev.
3. **Keep `patches/diffusers_offload_cache.patch`** — offloads `transformer` to CPU during `Caching latents` when `--offload` is enabled so it doesn't collide with Qwen3-VL on 24 GB.
4. **Never let `pip`/`uv` overwrite `+rocm7.1` PyTorch wheels** — `setup.sh` enforces ROCm constraints.
5. **Never commit `.env`, `config.json`, `.venv/`, `diffusers/`, `output/`, or `tmp*.sh`**.
