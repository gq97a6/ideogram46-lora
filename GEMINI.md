# ideogram46-lora (Project Guide)

Self-contained, reproducible **Ideogram 4.6 dev** LoRA trainer for Linux + AMD ROCm (24 GB VRAM, e.g. RX 7900 XTX), built directly on Hugging Face `diffusers` (`train_dreambooth_lora_ideogram4_6.py`) and `infer_lora.py`.

## Repository Layout

- `cli.sh` / `cli.py` — Arrow-key Textual TUI; edits a single gitignored `config.json` live on disk (created from `config.example.json`) and suspends cleanly to run tools with full terminal output.
- `setup.sh` — Installs `uv` (if needed), creates standalone Python 3.12 `.venv`, installs PyTorch `rocm7.1` wheels + `diffusers` (editable) + `requirements_ideogram4_6.txt`, and applies `patches/diffusers_offload_cache.patch`.
- `train.sh` — Native `bf16` single-GPU training wrapper (`<2 s/it` at `512px`, `max_sequence_length=256`, `rank=16`, attention LoRA layers).
- `infer.sh` / `infer_lora.py` — Inference wrapper using `pipe.enable_model_cpu_offload()` so transformer + Qwen3-VL text encoder fit in 24 GB VRAM.
- `make_metadata.py` — Zero-dependency script converting image + `.txt` sidecar captions into `metadata.jsonl` (`imagefolder` format).
- `auto_caption.py` — Zero-dependency auto-captioner using any local OpenAI-compatible Vision LLM endpoint (defaults to LM Studio `http://localhost:1234/v1`, auto-detects loaded model, outputs Ideogram JSON or plain text, supports `--make-metadata`).
- `convert_to_comfy.py` — Lossless Diffusers -> ComfyUI Ideogram 4.6 LoRA converter (fuses `to_q/to_k/to_v` into block-diagonal `qkv` and renames `transformer.` -> `diffusion_model.` and `to_out.0` -> `o`).
- `export_to_comfy.sh` / `export_to_comfy.py` — Batch-converts all `checkpoint-N` + final LoRAs from a training output dir into a ComfyUI `models/loras` dir as `<prefix>-<step>.safetensors`.
- `bucket_comfy_images.py` — Reads ComfyUI PNG `prompt` metadata and organizes outputs into nested folders by 1–4 parameters (`--params lora,strength,steps,seed`) with optional `--grid` X/Y sheet.
- `comfy_matrix.py` — Queues a Cartesian product (`loras × strengths × seeds × prompts`) to ComfyUI's `/prompt` API from an exported `workflow_api.json` (auto-detects LoRA, seed, and prompt nodes).
- `patches/diffusers_offload_cache.patch` — Moves `transformer` to CPU during `Caching latents` when `--offload` is enabled, preventing 24 GB OOM while Qwen3-VL caches text embeddings.
- `examples/sks-dog/` — Public 5-image `diffusers/dog-example` dataset + Ideogram JSON `metadata.jsonl`.
- `.env.example` — Template for `HF_TOKEN` (`.env` is gitignored).

## Critical ROCm 7.1 / 24 GB Guardrails

1. **Never set `PYTORCH_HIP_ALLOC_CONF=expandable_segments:True`** on ROCm 7.1 — it triggers KFD `Memory access fault: Page not present` during CPU↔GPU model offloading. Both `train.sh` and `infer.sh` explicitly `unset` it.
2. **Keep `--disable_training_autocast` and `--fp32_trainable_params`** — required by Ideogram 4.6 dev so mixed-precision autocast doesn't corrupt the forward pass.
3. **Keep `--max_sequence_length=256`** (for short/medium captions) and `--lora_layers="to_q,to_k,to_v,to_out.0"` — avoids the `2048`-token default padding overhead and keeps VRAM below the allocator-stall ceiling (`<2 s/it` vs `6+ s/it`).
4. **Never let `pip`/`uv` overwrite `+rocm7.1` PyTorch wheels** — `setup.sh` pins the ROCm torch stack via a constraints file before installing `diffusers` dependencies.
5. **Pin discrete GPU on dual-GPU AMD systems** — `ROCR_VISIBLE_DEVICES=0` and `HIP_VISIBLE_DEVICES=0` exclude integrated Radeon GPUs.
6. **Keep `enable_model_cpu_offload()` in `infer_lora.py`** — `.to("cuda")` OOMs on 24 GB by loading both the 18.6 GB transformer and 16 GB text encoder simultaneously.
7. **Never commit `.env`, `.venv/`, `diffusers/`, `local_model/`, or `output/`** — all are excluded in `.gitignore`.
