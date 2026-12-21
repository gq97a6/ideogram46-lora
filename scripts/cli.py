#!/usr/bin/env python3
"""Arrow-key TUI for ideogram46-lora with live config.json persistence."""

from __future__ import annotations

import copy
import json
import os
import shlex
import subprocess
import sys
from pathlib import Path
from typing import Any

from textual.app import App, ComposeResult
from textual.binding import Binding
from textual.containers import Horizontal, Vertical, VerticalScroll
from textual.theme import Theme
from textual.widgets import Button, Footer, Header, Input, Label, ListItem, ListView, Static, Switch

AMBER_THEME = Theme(
    name="amber",
    primary="#FF8F00",
    secondary="#737373",
    accent="#FF8F00",
    foreground="#FAFAFA",
    background="#0E0E0E",
    surface="#181818",
    panel="#242424",
    success="#4ADE80",
    warning="#FACC15",
    error="#F87171",
    dark=True,
)

ROOT = Path(__file__).resolve().parent.parent
SCRIPTS = ROOT / "scripts"
CONFIG_PATH = ROOT / "config.json"
EXAMPLE_CONFIG_PATH = ROOT / "config.example.json"
ENV_PATH = ROOT / ".env"

DEFAULT_CONFIG: dict[str, Any] = {
    "project_name": "sks-dog",
    "dataset_dir": "./examples/sks-dog",
    "output_dir": "./output/sks-dog",
    "hf_home": "",
    "comfy_loras_dir": "",
    "export_prefix": "sks-dog",
    "instance_prompt": "a photo of sks_dog",
    "trigger_word": "sks_dog",
    "resolution": 512,
    "max_sequence_length": 256,
    "max_train_steps": 500,
    "checkpointing_steps": 250,
    "rank": 16,
    "lr": "1e-4",
    "lora_layers": "to_q,to_k,to_v,to_out.0",
    "training_adapter": "ostris/ideogram_4_training_adapter/ideogram46_training_adapter_v1.safetensors",
    "resume_from_checkpoint": "",
    "vlm_url": "http://localhost:1234/v1",
    "vlm_model": "",
    "vlm_format": "json",
    "vlm_comment": "",
    "vlm_max_tokens": 220,
    "vlm_overwrite": False,
    "vlm_make_metadata": True,
    "infer_lora": "./output/sks-dog",
    "infer_prompt": '{"high_level_description":"A photo of sks_dog on a sunny beach wearing sunglasses"}',
    "infer_width": 768,
    "infer_height": 768,
    "infer_steps": 12,
    "infer_guidance": 1.0,
    "infer_output": "./output/sks-dog/sample.png",
    "bucket_images_dir": "",
    "bucket_output_dir": "",
    "bucket_params": "lora,strength",
    "bucket_mode": "copy",
    "bucket_grid": True,
    "matrix_workflow": "./comfy-workflows/ideogram46-api.json",
    "matrix_comfy_url": "http://127.0.0.1:8188",
    "matrix_loras": "sks-dog-250.safetensors,sks-dog-500.safetensors",
    "matrix_strengths": "0.7,1.0,1.3",
    "matrix_seeds": "741928365,209384716,883412059",
    "matrix_prompts": "",
    "matrix_prompts_file": "./examples/prompts.txt",
    "matrix_dry_run": False,
}

# key -> (label, type, hint)
FIELD_META: dict[str, tuple[str, str, str]] = {
    "project_name": ("Project name", "str", "Logical name for this LoRA project"),
    "dataset_dir": ("Dataset folder", "str", "Folder with images (+ .txt or metadata.jsonl)"),
    "output_dir": ("Output folder", "str", "Where checkpoints and final LoRA are saved"),
    "hf_home": ("HF Home", "str", "Hugging Face cache directory (HF_HOME); empty = ~/.cache/huggingface"),
    "hf_token": (
        "HF Token (.env)",
        "secret",
        "Hugging Face token for gated ideogram-ai/Ideogram-4.6-dev (saved to .env, never config.json)",
    ),
    "comfy_loras_dir": ("ComfyUI LoRAs dir", "str", "Destination models/loras folder for ComfyUI export"),
    "export_prefix": ("Export prefix", "str", "Filename prefix (e.g. 'dogs' -> dogs-250.safetensors)"),
    "instance_prompt": ("Instance prompt", "str", "Fallback prompt passed to trainer"),
    "trigger_word": ("Trigger word", "str", "Optional subject trigger word for captioning"),
    "resolution": ("Resolution", "int", "512 = fastest (<2s/it); 768 = sharper fine details (multiple of 16)"),
    "max_sequence_length": ("Max seq length", "int", "256 for short captions (<200 words); 512+ for long JSON"),
    "max_train_steps": ("Max train steps", "int", "500 for small subject; 600-800 for ~20 imgs; 1500+ for 80+ imgs"),
    "checkpointing_steps": ("Checkpoint every", "int", "Save checkpoint every N steps (e.g. 200 or 250)"),
    "rank": ("LoRA rank", "int", "16 for single subjects; 32-64 for broader concepts or heavy styles"),
    "lr": ("Learning rate", "str", "1e-4 with training adapter; 1e-5 to 2e-5 without adapter"),
    "lora_layers": (
        "Target modules",
        "str",
        "Attention: to_q,to_k,to_v,to_out.0 | +MLP (heavy style/concepts): add ,w1,w2,w3",
    ),
    "training_adapter": (
        "Training adapter",
        "str",
        "De-distillation adapter (recommended for 1e-4); leave empty to disable",
    ),
    "resume_from_checkpoint": (
        "Resume checkpoint",
        "str",
        "Empty = start from 0 | 'latest' or 'checkpoint-1000' to continue an existing run",
    ),
    "vlm_url": ("VLM API URL", "str", "OpenAI-compatible endpoint (LM Studio: http://localhost:1234/v1)"),
    "vlm_model": ("VLM model ID", "str", "Empty = auto-detect first loaded model from /v1/models"),
    "vlm_format": ("Caption format", "str", "'json' (Ideogram 4.6 schema) or 'text'"),
    "vlm_comment": ("Extra instructions", "str", "Optional custom note appended to the VLM prompt"),
    "vlm_max_tokens": ("VLM max tokens", "int", "Keep <=220 so captions stay under max_sequence_length=256"),
    "vlm_overwrite": ("Overwrite .txt", "bool", "Overwrite existing .txt captions (off = resume)"),
    "vlm_make_metadata": ("Build metadata.jsonl", "bool", "Run make_metadata.py automatically after captioning"),
    "infer_lora": ("LoRA path", "str", "Output folder or checkpoint-N folder to test"),
    "infer_prompt": ("Prompt", "str", "Ideogram JSON or text prompt for test generation"),
    "infer_width": ("Width", "int", "Output image width (e.g. 768 or 1024)"),
    "infer_height": ("Height", "int", "Output image height (e.g. 768 or 1024)"),
    "infer_steps": ("Sampling steps", "int", "12 (native distilled) or 20-30 with guidance > 1"),
    "infer_guidance": ("Guidance scale", "float", "1.0 for native 12-step; 2.0-3.0 for CFG"),
    "infer_output": ("Output image", "str", "Path to save generated test PNG"),
    "bucket_images_dir": ("ComfyUI PNGs folder", "str", "Folder containing ComfyUI-generated .png images"),
    "bucket_output_dir": ("Bucket output folder", "str", "Empty = <ComfyUI PNGs folder>/bucketed"),
    "bucket_params": (
        "Params (1-4)",
        "str",
        "Comma-separated: lora, strength, steps, seed, cfg, mu, std, alpha, resolution, sampler",
    ),
    "bucket_mode": ("File mode", "str", "'copy' (safe default), 'move', or 'symlink'"),
    "bucket_grid": ("Generate X/Y grid", "bool", "Also save labeled grid.png when exactly 2 params are given"),
    "matrix_workflow": ("Workflow API JSON", "str", "Exported from ComfyUI via File -> Export (API)"),
    "matrix_comfy_url": ("ComfyUI URL", "str", "ComfyUI server URL (default: http://127.0.0.1:8188)"),
    "matrix_loras": ("LoRAs (comma)", "str", "Comma-separated LoRA filenames in ComfyUI (empty = keep workflow)"),
    "matrix_strengths": ("Strengths (comma)", "str", "Comma-separated strengths, e.g. 0.7,1.0,1.3,1.5"),
    "matrix_seeds": ("Seeds (comma)", "str", "Comma-separated seeds, e.g. 42,100,999"),
    "matrix_prompts": ("Prompts ('|' sep)", "str", "Prompts separated by '|' (empty = keep workflow prompt)"),
    "matrix_prompts_file": ("Prompts file", "str", "Optional .txt file with one prompt per line"),
    "matrix_dry_run": ("Dry run", "bool", "Preview detected nodes and job count without queueing"),
}

SECTIONS: list[tuple[str, str, str, list[str]]] = [
    (
        "train",
        "Train LoRA",
        "Start Training",
        [
            "project_name",
            "dataset_dir",
            "output_dir",
            "hf_home",
            "hf_token",
            "instance_prompt",
            "resolution",
            "max_sequence_length",
            "max_train_steps",
            "checkpointing_steps",
            "rank",
            "lr",
            "lora_layers",
            "training_adapter",
            "resume_from_checkpoint",
        ],
    ),
    (
        "caption",
        "Auto-Caption",
        "Start Captioning",
        [
            "dataset_dir",
            "vlm_url",
            "vlm_model",
            "vlm_format",
            "trigger_word",
            "vlm_comment",
            "vlm_max_tokens",
            "vlm_overwrite",
            "vlm_make_metadata",
        ],
    ),
    (
        "metadata",
        "Build metadata.jsonl",
        "Build metadata.jsonl",
        ["dataset_dir", "instance_prompt"],
    ),
    (
        "export",
        "Export to ComfyUI",
        "Export & Convert",
        ["output_dir", "comfy_loras_dir", "export_prefix"],
    ),
    (
        "bucket",
        "Bucket ComfyUI PNGs",
        "Bucket Images",
        ["bucket_images_dir", "bucket_params", "bucket_output_dir", "bucket_mode", "bucket_grid"],
    ),
    (
        "matrix",
        "ComfyUI Matrix",
        "Queue Matrix",
        [
            "matrix_workflow",
            "matrix_comfy_url",
            "matrix_loras",
            "matrix_strengths",
            "matrix_seeds",
            "matrix_prompts",
            "matrix_prompts_file",
            "matrix_dry_run",
        ],
    ),
    (
        "infer",
        "Test Inference",
        "Generate Image",
        [
            "infer_lora",
            "infer_prompt",
            "infer_width",
            "infer_height",
            "infer_steps",
            "infer_guidance",
            "infer_output",
            "hf_home",
            "hf_token",
        ],
    ),
    (
        "config",
        "All Settings",
        "",
        list(FIELD_META.keys()),
    ),
    (
        "setup",
        "Run Setup",
        "Run setup.sh",
        [],
    ),
    (
        "troubleshooting",
        "Troubleshooting",
        "",
        [],
    ),
]

TROUBLESHOOTING_QA: list[tuple[str, str]] = [
    (
        "Generated images look like CGI, watercolor, or have weird faces",
        "Ideogram 4.6 dev is a distilled 12-step model. Keep Training adapter enabled when training at "
        "LR=1e-4 — it temporarily reverses distillation during training (and is not saved into your LoRA). "
        "If training without the adapter, lower LR to 1e-5..2e-5. For an already-trained LoRA that looks "
        "soft at 12 steps, try 20-28 steps with guidance 2.0-2.5.",
    ),
    (
        "LoRA has zero effect in ComfyUI (even at high strength)",
        "Diffusers saves transformer.layers.N.attention.{to_q,to_k,to_v,to_out.0}, while ComfyUI expects "
        "diffusion_model.layers.N.attention.{qkv,o} (fused QKV). Always run Export to ComfyUI "
        "(./scripts/export_to_comfy.sh) first, then use strength_model=1.0 and strength_clip=0.0 "
        "(or LoraLoaderModelOnly).",
    ),
    (
        "ValueError: --image_column 'image' not found (Dataset columns: text)",
        "Hugging Face datasets misdetects folders containing .txt files as text-only datasets. "
        "Run Build metadata.jsonl (make_metadata.py), which builds metadata.jsonl and moves .txt "
        "files into .txt_backup/ automatically.",
    ),
    (
        "How to pick the best checkpoint & tune strength in ComfyUI",
        "Test checkpoints (200, 400, 600, 800) with the same seed and strength_model=1.0 on 1 dataset "
        "prompt + 2 unseen prompts:\n"
        "• Clean image but weak concept -> use a later checkpoint.\n"
        "• Strong concept + obeys new prompts -> sweet spot.\n"
        "• Waxy, distorted, or repeats training poses/backgrounds -> earlier checkpoint or lower "
        "strength_model (0.7-0.85). Never push strength past ~1.2.",
    ),
    (
        "What are Target modules (to_q,to_k,to_v,to_out.0 vs w1,w2,w3)?",
        "• Attention (to_q,to_k,to_v,to_out.0): binds prompts to subjects, faces, objects, and layout. "
        "Fastest (<2 s/it) and enough for single subjects.\n"
        "• MLP (w1,w2,w3) + adaln_modulation: stores broader textures, lighting, and heavy style or "
        "general concept shifts. Slower — add ,w1,w2,w3 when attention-only misses fine detail even at rank 32.",
    ),
    (
        "How Resolution, Max seq length, and Rank affect speed & quality",
        "• Resolution: 512 is fastest (<2 s/it); 768 gives much cleaner fine details when generating at "
        "1024+. Avoid force-upscaling blurry low-res source images.\n"
        "• Max seq length: 256 fits ~180-200 words (~500 chars) cleanly. 2048 slows steps ~3x. If any "
        "caption exceeds the limit, caching errors immediately before step 1 — bump to 384 or 512.\n"
        "• Rank: 16 for single subjects; 32-64 for broader concepts or heavy styles.",
    ),
    (
        "Background color or lighting from training photos bleeds into outputs",
        "Any constant visual element across your dataset that isn't mentioned in metadata.jsonl gets "
        "baked into the trigger word. Explicitly describe background color, lighting, camera angle, "
        "and pose in every caption (Auto-Caption does this automatically).",
    ),
    (
        "How many images and steps do I need?",
        "• Single subject: 5-20 varied photos, 400-800 steps (rank 16, attention-only).\n"
        "• Broader concept / heavy style: 50-150+ varied photos, 1500-3000 steps (rank 32-64, "
        "attention + w1,w2,w3, LR 5e-5..1e-4). On ~20 images, cap around 600-800 steps to avoid overfitting.",
    ),
    (
        "Where is the model stored? Does it re-download from Hugging Face?",
        "train.sh and infer.sh pull ideogram-ai/Ideogram-4.6-dev once into "
        "HF_HOME/hub/ (default ~/.cache/huggingface/hub/) and reuse the cache on every subsequent run. "
        "Set 'HF Home' (HF_HOME) to change where Hugging Face stores models.",
    ),
    (
        "401 Unauthorized or AttributeError: 'NoneType' object has no attribute 'requires_grad_'",
        "ideogram-ai/Ideogram-4.6-dev is a gated Hugging Face repository. Without a valid HF_TOKEN "
        "(or if the license wasn't accepted on Hugging Face), text_encoder fails with 401 and stays None.\n"
        "• Accept the license at https://huggingface.co/ideogram-ai/Ideogram-4.6-dev\n"
        "• Create a read token at https://huggingface.co/settings/tokens and paste it into the "
        "'HF Token (.env)' field in Train LoRA / All Settings (or set HF_TOKEN=hf_... in .env).",
    ),
    (
        "ROCm 7.1 GPU memory fault (Page not present) or 24 GB OOM",
        "• Never set PYTORCH_HIP_ALLOC_CONF=expandable_segments:True on ROCm 7.1 — it triggers KFD "
        "page faults during CPU<->GPU offloading (train.sh and infer.sh unset it automatically).\n"
        "• Make sure patches/diffusers_offload_cache.patch is applied (./setup.sh applies it) so the "
        "transformer offloads to CPU while Qwen3-VL caches text embeddings.",
    ),
]


def load_hf_token() -> str:
    if not ENV_PATH.is_file():
        return ""
    try:
        for raw_line in ENV_PATH.read_text(encoding="utf-8").splitlines():
            line = raw_line.strip()
            if not line or line.startswith("#"):
                continue
            if line.startswith("export "):
                line = line[7:].strip()
            if line.startswith("HF_TOKEN="):
                val = line.split("=", 1)[1].strip()
                if len(val) >= 2 and val[0] == val[-1] and val[0] in ("'", '"'):
                    val = val[1:-1]
                return val.strip()
    except Exception:
        pass
    return ""


def save_hf_token(token: str) -> None:
    token = token.strip()
    lines: list[str] = []
    if ENV_PATH.is_file():
        try:
            lines = ENV_PATH.read_text(encoding="utf-8").splitlines()
        except Exception:
            lines = []
    filtered = [
        line
        for line in lines
        if not line.strip().removeprefix("export ").strip().startswith("HF_TOKEN=")
    ]
    if token:
        filtered.append(f"HF_TOKEN={token}")
    tmp = ENV_PATH.with_suffix(".env.tmp")
    tmp.write_text("\n".join(filtered) + ("\n" if filtered else ""), encoding="utf-8")
    os.chmod(tmp, 0o600)
    os.replace(tmp, ENV_PATH)


def resolve_hf_home(cfg: dict[str, Any] | None = None) -> Path:
    configured = str((cfg or {}).get("hf_home", "")).strip()
    if configured:
        return Path(configured).expanduser()
    return Path(os.environ.get("HF_HOME", str(Path.home() / ".cache" / "huggingface"))).expanduser()


def has_hf_auth(cfg: dict[str, Any] | None = None) -> bool:
    if load_hf_token():
        return True
    if os.environ.get("HF_TOKEN", "").strip() or os.environ.get("HUGGING_FACE_HUB_TOKEN", "").strip():
        return True
    token_file = resolve_hf_home(cfg) / "token"
    try:
        return token_file.is_file() and bool(token_file.read_text(encoding="utf-8").strip())
    except Exception:
        return False


def needs_hf_auth() -> bool:
    return os.environ.get("HF_HUB_OFFLINE", "0") != "1"


def load_config() -> dict[str, Any]:
    base = copy.deepcopy(DEFAULT_CONFIG)
    if EXAMPLE_CONFIG_PATH.is_file():
        try:
            base.update(json.loads(EXAMPLE_CONFIG_PATH.read_text(encoding="utf-8")))
        except Exception:
            pass
    if CONFIG_PATH.is_file():
        try:
            base.update(json.loads(CONFIG_PATH.read_text(encoding="utf-8")))
        except Exception:
            pass
    else:
        save_config(base)
    base.pop("hf_token", None)
    return base


def save_config(cfg: dict[str, Any]) -> None:
    clean = {k: v for k, v in cfg.items() if k != "hf_token"}
    tmp = CONFIG_PATH.with_suffix(".json.tmp")
    tmp.write_text(json.dumps(clean, indent=2, ensure_ascii=False) + "\n", encoding="utf-8")
    os.replace(tmp, CONFIG_PATH)


def build_command(section_id: str, cfg: dict[str, Any]) -> tuple[list[str], dict[str, str] | None] | None:
    if section_id == "train":
        env = {
            "DATA_DIR": str(cfg["dataset_dir"]),
            "OUTPUT_DIR": str(cfg["output_dir"]),
            "INSTANCE_PROMPT": str(cfg["instance_prompt"]),
            "RESOLUTION": str(cfg["resolution"]),
            "MAX_SEQUENCE_LENGTH": str(cfg["max_sequence_length"]),
            "MAX_TRAIN_STEPS": str(cfg["max_train_steps"]),
            "CHECKPOINTING_STEPS": str(cfg["checkpointing_steps"]),
            "RANK": str(cfg["rank"]),
            "LR": str(cfg["lr"]),
            "LORA_LAYERS": str(cfg["lora_layers"]),
            "TRAINING_ADAPTER": str(cfg["training_adapter"]),
        }
        if str(cfg.get("resume_from_checkpoint", "")).strip():
            env["RESUME_FROM_CHECKPOINT"] = str(cfg["resume_from_checkpoint"]).strip()
        if str(cfg.get("hf_home", "")).strip():
            env["HF_HOME"] = str(Path(str(cfg["hf_home"]).strip()).expanduser())
        return [str(SCRIPTS / "train.sh")], env

    if section_id == "caption":
        cmd = [
            sys.executable,
            str(SCRIPTS / "auto_caption.py"),
            str(cfg["dataset_dir"]),
            "--url",
            str(cfg["vlm_url"]),
            "--format",
            str(cfg["vlm_format"]),
            "--max-tokens",
            str(cfg["vlm_max_tokens"]),
        ]
        if cfg.get("vlm_model"):
            cmd += ["--model", str(cfg["vlm_model"])]
        if cfg.get("trigger_word"):
            cmd += ["--trigger", str(cfg["trigger_word"])]
        if cfg.get("vlm_comment"):
            cmd += ["--comment", str(cfg["vlm_comment"])]
        if cfg.get("vlm_overwrite"):
            cmd += ["--overwrite"]
        if cfg.get("vlm_make_metadata"):
            cmd += ["--make-metadata"]
        return cmd, None

    if section_id == "metadata":
        cmd = [sys.executable, str(SCRIPTS / "make_metadata.py"), str(cfg["dataset_dir"])]
        if cfg.get("instance_prompt"):
            cmd += ["--default-caption", str(cfg["instance_prompt"])]
        return cmd, None

    if section_id == "export":
        if not str(cfg.get("comfy_loras_dir", "")).strip():
            return None
        prefix = str(cfg.get("export_prefix", "")).strip() or str(cfg.get("project_name", "")).strip() or "lora"
        return [
            str(SCRIPTS / "export_to_comfy.sh"),
            str(cfg["output_dir"]),
            str(cfg["comfy_loras_dir"]),
            prefix,
        ], None

    if section_id == "bucket":
        if not str(cfg.get("bucket_images_dir", "")).strip():
            return None
        cmd = [
            sys.executable,
            str(SCRIPTS / "bucket_comfy_images.py"),
            str(cfg["bucket_images_dir"]),
            "--params",
            str(cfg["bucket_params"]),
            "--mode",
            str(cfg["bucket_mode"]),
        ]
        if str(cfg.get("bucket_output_dir", "")).strip():
            cmd += ["--output-dir", str(cfg["bucket_output_dir"])]
        if cfg.get("bucket_grid"):
            cmd += ["--grid"]
        return cmd, None

    if section_id == "matrix":
        if not str(cfg.get("matrix_workflow", "")).strip():
            return None
        cmd = [
            sys.executable,
            str(SCRIPTS / "comfy_matrix.py"),
            str(cfg["matrix_workflow"]),
            "--url",
            str(cfg["matrix_comfy_url"]),
        ]
        if str(cfg.get("matrix_loras", "")).strip():
            cmd += ["--loras", str(cfg["matrix_loras"])]
        if str(cfg.get("matrix_strengths", "")).strip():
            cmd += ["--strengths", str(cfg["matrix_strengths"])]
        if str(cfg.get("matrix_seeds", "")).strip():
            cmd += ["--seeds", str(cfg["matrix_seeds"])]
        if str(cfg.get("matrix_prompts", "")).strip():
            cmd += ["--prompts", str(cfg["matrix_prompts"])]
        if str(cfg.get("matrix_prompts_file", "")).strip():
            cmd += ["--prompts-file", str(cfg["matrix_prompts_file"])]
        if cfg.get("matrix_dry_run"):
            cmd += ["--dry-run"]
        return cmd, None

    if section_id == "infer":
        cmd = [
            str(SCRIPTS / "infer.sh"),
            "--lora",
            str(cfg["infer_lora"]),
            "--prompt",
            str(cfg["infer_prompt"]),
            "--width",
            str(cfg["infer_width"]),
            "--height",
            str(cfg["infer_height"]),
            "--num-steps",
            str(cfg["infer_steps"]),
            "--guidance-scale",
            str(cfg["infer_guidance"]),
            "--output",
            str(cfg["infer_output"]),
        ]
        hf_home = str(cfg.get("hf_home", "")).strip()
        env = {"HF_HOME": str(Path(hf_home).expanduser())} if hf_home else None
        return cmd, env

    if section_id == "setup":
        hf_home = str(cfg.get("hf_home", "")).strip()
        env = {"HF_HOME": str(Path(hf_home).expanduser())} if hf_home else None
        return [str(ROOT / "setup.sh")], env

    return None


class IdeogramApp(App):
    TITLE = "ideogram46-lora"
    SUB_TITLE = ""

    CSS = """
    Screen {
        layout: vertical;
    }
    HeaderIcon {
        display: none;
    }
    #main {
        height: 1fr;
    }
    #sidebar {
        width: 26;
        background: $surface;
        border-right: solid #333333;
        padding: 1 0;
    }
    #sidebar ListItem {
        padding: 1 2;
        height: auto;
        align: left middle;
        background: transparent;
    }
    #sidebar ListItem:hover {
        background: #333333;
        color: #FFFFFF;
    }
    #sidebar ListItem.--highlight {
        background: #FF8F00;
        color: #0E0E0E;
        text-style: bold;
    }
    #sidebar ListItem.--highlight:hover {
        background: #FFA733;
        color: #0E0E0E;
    }
    #form-pane {
        width: 1fr;
        background: $background;
        padding: 1 2;
    }
    #fields-container {
        height: auto;
    }
    #section-title {
        text-style: bold;
        color: #FF8F00;
        margin-bottom: 1;
    }
    .field-block {
        height: auto;
        margin-bottom: 1;
    }
    .field-label {
        text-style: bold;
        color: $foreground;
    }
    .field-hint {
        color: #9A9A9A;
        margin-bottom: 0;
    }
    Input {
        background: $surface;
        border: solid #333333;
    }
    Input:focus {
        border: solid #FF8F00;
    }
    Switch.-on > .switch--slider {
        color: #FF8F00;
    }
    .switch-row {
        height: auto;
        align: left middle;
    }
    #action-bar {
        height: auto;
        margin-top: 1;
        align: left middle;
    }
    #run-btn {
        background: #FF8F00;
        color: #0E0E0E;
        text-style: bold;
        border: none;
    }
    #run-btn:hover, #run-btn:focus {
        background: #FFA733;
        color: #0E0E0E;
    }
    .qa-card {
        height: auto;
        background: $surface;
        border-left: thick #FF8F00;
        padding: 1 2;
        margin-bottom: 1;
    }
    .qa-q {
        text-style: bold;
        color: #FF8F00;
        margin-bottom: 1;
    }
    .qa-a {
        color: $foreground;
    }
    """

    BINDINGS = [
        Binding("ctrl+r", "run_current", "Run tool", priority=True),
        Binding("ctrl+c", "quit", "Quit", priority=True),
        Binding("ctrl+q", "quit", "Quit", show=False, priority=True),
        Binding("escape", "focus_sidebar", "Sidebar"),
        Binding("down", "nav_down", "Next field", show=False, priority=True),
        Binding("up", "nav_up", "Prev field", show=False, priority=True),
    ]

    def __init__(self) -> None:
        super().__init__()
        self.cfg = load_config()
        self.current_section = SECTIONS[0][0]
        self._loading_form = False

    def compose(self) -> ComposeResult:
        yield Header()
        with Horizontal(id="main"):
            yield ListView(
                *[ListItem(Label(title), id=f"nav-{sid}") for sid, title, _, _ in SECTIONS],
                id="sidebar",
            )
            with VerticalScroll(id="form-pane"):
                yield Static("", id="section-title")
                yield Vertical(id="fields-container")
                with Horizontal(id="action-bar"):
                    yield Button("Run", id="run-btn", variant="success")
        yield Footer()

    def on_mount(self) -> None:
        self.register_theme(AMBER_THEME)
        self.theme = "amber"
        sidebar = self.query_one("#sidebar", ListView)
        sidebar.index = 0
        self._load_section(self.current_section)

    def _section_info(self, sid: str) -> tuple[str, str, str, list[str]]:
        for s in SECTIONS:
            if s[0] == sid:
                return s
        return SECTIONS[0]

    def _set_status(self, msg: str, error: bool = False) -> None:
        if error:
            self.notify(msg, severity="error")

    def _load_section(self, sid: str) -> None:
        self._loading_form = True
        self.current_section = sid
        _, title, run_label, keys = self._section_info(sid)

        self.query_one("#section-title", Static).update(title)
        container = self.query_one("#fields-container", Vertical)
        container.remove_children()

        if sid == "setup":
            container.mount(
                Static(
                    "Rebuilds .venv with standalone Python 3.12, PyTorch ROCm 7.1 wheels, "
                    "and patched diffusers.\nPress Run (Ctrl+R) to execute ./setup.sh."
                )
            )
        elif sid == "troubleshooting":
            for q, a in TROUBLESHOOTING_QA:
                container.mount(
                    Vertical(
                        Static(f"Q: {q}", classes="qa-q"),
                        Static(a, classes="qa-a"),
                        classes="qa-card",
                    )
                )
        else:
            for key in keys:
                label, typ, hint = FIELD_META[key]
                val = load_hf_token() if key == "hf_token" else self.cfg.get(key, "")
                if typ == "bool":
                    block = Vertical(
                        Horizontal(
                            Switch(value=bool(val), id=f"field-{key}"),
                            Label(f"  {label}", classes="field-label"),
                            classes="switch-row",
                        ),
                        Label(hint, classes="field-hint"),
                        classes="field-block",
                    )
                else:
                    block = Vertical(
                        Label(label, classes="field-label"),
                        Label(hint, classes="field-hint"),
                        Input(
                            value="" if val is None else str(val),
                            password=(typ == "secret"),
                            id=f"field-{key}",
                        ),
                        classes="field-block",
                    )
                container.mount(block)

        run_btn = self.query_one("#run-btn", Button)
        if run_label:
            run_btn.label = f"{run_label} (Ctrl+R)"
            run_btn.display = True
        else:
            run_btn.display = False

        self._loading_form = False

    def on_list_view_highlighted(self, event: ListView.Highlighted) -> None:
        if event.item and event.item.id and event.item.id.startswith("nav-"):
            sid = event.item.id[4:]
            if sid != self.current_section:
                self._load_section(sid)

    def _focus_first_field(self) -> None:
        inputs = list(self.query("#fields-container Input, #fields-container Switch"))
        if inputs:
            inputs[0].focus()
            return
        run_btn = self.query_one("#run-btn", Button)
        if run_btn.display:
            run_btn.focus()
        else:
            self.query_one("#form-pane", VerticalScroll).focus()

    def on_list_view_selected(self, event: ListView.Selected) -> None:
        if event.item and event.item.id and event.item.id.startswith("nav-"):
            sid = event.item.id[4:]
            if sid != self.current_section:
                self._load_section(sid)
            self.call_after_refresh(self._focus_first_field)

    def on_input_changed(self, event: Input.Changed) -> None:
        if self._loading_form or not event.input.id or not event.input.id.startswith("field-"):
            return
        key = event.input.id[6:]
        _, typ, _ = FIELD_META[key]
        raw = event.value
        if key == "hf_token":
            save_hf_token(raw)
            self._set_status("Saved HF_TOKEN -> .env")
            return
        try:
            if typ == "int":
                if raw.strip() == "":
                    return
                parsed: Any = int(raw.strip())
            elif typ == "float":
                if raw.strip() == "":
                    return
                parsed = float(raw.strip())
            else:
                parsed = raw
        except ValueError:
            self._set_status(f"Invalid {typ} for {key}: {raw!r}", error=True)
            return

        self.cfg[key] = parsed
        save_config(self.cfg)
        self._set_status(f"Saved {key} -> {CONFIG_PATH.name}")

    def on_switch_changed(self, event: Switch.Changed) -> None:
        if self._loading_form or not event.switch.id or not event.switch.id.startswith("field-"):
            return
        key = event.switch.id[6:]
        self.cfg[key] = bool(event.value)
        save_config(self.cfg)
        self._set_status(f"Saved {key}={event.value} -> {CONFIG_PATH.name}")

    def on_button_pressed(self, event: Button.Pressed) -> None:
        if event.button.id == "run-btn":
            self.action_run_current()

    def action_focus_sidebar(self) -> None:
        self.query_one("#sidebar", ListView).focus()

    def action_nav_down(self) -> None:
        sidebar = self.query_one("#sidebar", ListView)
        pane = self.query_one("#form-pane", VerticalScroll)
        if self.focused is sidebar:
            sidebar.action_cursor_down()
        elif self.focused is pane:
            pane.scroll_down()
        else:
            self.screen.focus_next()

    def action_nav_up(self) -> None:
        sidebar = self.query_one("#sidebar", ListView)
        pane = self.query_one("#form-pane", VerticalScroll)
        if self.focused is sidebar:
            sidebar.action_cursor_up()
        elif self.focused is pane:
            pane.scroll_up()
        else:
            self.screen.focus_previous()

    def action_run_current(self) -> None:
        if self.current_section in ("train", "infer") and needs_hf_auth() and not has_hf_auth(self.cfg):
            self._set_status(
                "Missing HF Token (.env) for gated ideogram-ai/Ideogram-4.6-dev. "
                "Paste your hf_... token above.",
                error=True,
            )
            try:
                self.query_one("#field-hf_token", Input).focus()
            except Exception:
                pass
            return

        built = build_command(self.current_section, self.cfg)
        if built is None:
            if self.current_section == "export":
                self._set_status("Set 'ComfyUI LoRAs dir' before exporting.", error=True)
            elif self.current_section == "bucket":
                self._set_status("Set 'ComfyUI PNGs folder' before bucketing.", error=True)
            elif self.current_section == "matrix":
                self._set_status("Set 'Workflow API JSON' before queueing matrix.", error=True)
            return

        cmd, env_overrides = built
        env = os.environ.copy()
        if env_overrides:
            env.update(env_overrides)

        rendered = " ".join(shlex.quote(c) for c in cmd)
        prefix = (
            " ".join(f"{k}={shlex.quote(v)}" for k, v in env_overrides.items()) + " "
            if env_overrides
            else ""
        )

        with self.suspend():
            print(f"\n> {prefix}{rendered}\n", flush=True)
            try:
                proc = subprocess.run(cmd, cwd=str(ROOT), env=env)
                code = proc.returncode
            except KeyboardInterrupt:
                code = 130
                print("\nInterrupted.", flush=True)
            print(f"\n[Exit code: {code}] Press Enter to return to TUI...", end="", flush=True)
            try:
                input()
            except (EOFError, KeyboardInterrupt):
                pass

        self._set_status(f"Last run exited with code {code}", error=(code != 0))


def main() -> int:
    IdeogramApp().run()
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
