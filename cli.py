#!/usr/bin/env python3
"""Interactive form-driven CLI for ideogram46-lora.

All project settings live in a single file: config.json (auto-created from config.example.json).
Every tool opens a prefilled form where you can tweak one or more fields and commit to run.
"""

from __future__ import annotations

import copy
import json
import os
import shlex
import subprocess
import sys
from pathlib import Path
from typing import Any

try:
    from rich.console import Console
    from rich.panel import Panel
    from rich.table import Table
    from rich import box

    HAS_RICH = True
    console = Console()
except ImportError:
    HAS_RICH = False
    console = None  # type: ignore[assignment]

ROOT = Path(__file__).resolve().parent
CONFIG_PATH = ROOT / "config.json"
EXAMPLE_CONFIG_PATH = ROOT / "config.example.json"

DEFAULT_CONFIG: dict[str, Any] = {
    "project_name": "sks-dog",
    "dataset_dir": "./examples/sks-dog",
    "output_dir": "./output/sks-dog",
    "model_name": "",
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
    "vlm_url": "http://localhost:1234/v1",
    "vlm_model": "",
    "vlm_format": "json",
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
}


# Field metadata: key -> (label, type, hint)
FIELD_META: dict[str, tuple[str, str, str]] = {
    "project_name": ("Project name", "str", "Logical name for this LoRA project"),
    "dataset_dir": ("Dataset folder", "str", "Folder with images (+ .txt or metadata.jsonl)"),
    "output_dir": ("Output folder", "str", "Where checkpoints and final LoRA are saved"),
    "model_name": ("Base model", "str", "Empty = ./local_model if present, else ideogram-ai/Ideogram-4.6-dev"),
    "comfy_loras_dir": ("ComfyUI LoRAs dir", "str", "Destination models/loras folder for ComfyUI export"),
    "export_prefix": ("Export prefix", "str", "Filename prefix (e.g. 'dogs' -> dogs-250.safetensors)"),
    "instance_prompt": ("Instance prompt", "str", "Fallback prompt passed to trainer"),
    "trigger_word": ("Trigger word", "str", "Optional subject trigger word for captioning"),
    "resolution": ("Resolution", "int", "512 = fastest (<2s/it); 768 = sharper fine details (multiple of 16)"),
    "max_sequence_length": ("Max seq length", "int", "256 for short captions (<200 words); 512+ for long JSON"),
    "max_train_steps": ("Max train steps", "int", "500 for small subject; 600-800 for ~20 imgs; 1500+ for 80+ imgs"),
    "checkpointing_steps": ("Checkpoint every", "int", "Save checkpoint every N steps (e.g. 200 or 250)"),
    "rank": ("LoRA rank", "int", "16 for subjects; 32-64 for anatomy / heavy style"),
    "lr": ("Learning rate", "str", "1e-4 with training adapter; 1e-5 to 2e-5 without adapter"),
    "lora_layers": (
        "Target modules",
        "str",
        "Attention: to_q,to_k,to_v,to_out.0 | +MLP (style/anatomy): add ,w1,w2,w3",
    ),
    "training_adapter": (
        "Training adapter",
        "str",
        "De-distillation adapter (recommended for 1e-4); '-' to disable",
    ),
    "vlm_url": ("VLM API URL", "str", "OpenAI-compatible endpoint (LM Studio: http://localhost:1234/v1)"),
    "vlm_model": ("VLM model ID", "str", "Empty = auto-detect first loaded model from /v1/models"),
    "vlm_format": ("Caption format", "str", "'json' (Ideogram 4.6 schema) or 'text'"),
    "vlm_max_tokens": ("VLM max tokens", "int", "Keep <=220 so captions stay under max_sequence_length=256"),
    "vlm_overwrite": ("Overwrite .txt", "bool", "Overwrite existing .txt captions (false = resume)"),
    "vlm_make_metadata": ("Build metadata.jsonl", "bool", "Run make_metadata.py automatically after captioning"),
    "infer_lora": ("LoRA path", "str", "Output folder or checkpoint-N folder to test"),
    "infer_prompt": ("Prompt", "str", "Ideogram JSON or text prompt for test generation"),
    "infer_width": ("Width", "int", "Output image width (e.g. 768 or 1024)"),
    "infer_height": ("Height", "int", "Output image height (e.g. 768 or 1024)"),
    "infer_steps": ("Sampling steps", "int", "12 (native distilled) or 20-30 with guidance > 1"),
    "infer_guidance": ("Guidance scale", "float", "1.0 for native 12-step; 2.0-3.0 for CFG"),
    "infer_output": ("Output image", "str", "Path to save generated test PNG"),
}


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
        except Exception as e:
            print_warn(f"Could not parse {CONFIG_PATH.name}: {e} — using defaults")
    else:
        save_config(base)
    return base


def save_config(cfg: dict[str, Any]) -> None:
    CONFIG_PATH.write_text(json.dumps(cfg, indent=2, ensure_ascii=False) + "\n", encoding="utf-8")


def print_header(title: str, subtitle: str = "") -> None:
    if HAS_RICH:
        text = f"[bold cyan]{title}[/bold cyan]"
        if subtitle:
            text += f"\n[dim]{subtitle}[/dim]"
        console.print(Panel(text, box=box.ROUNDED, expand=False))
    else:
        print(f"\n=== {title} ===")
        if subtitle:
            print(subtitle)


def print_info(msg: str) -> None:
    if HAS_RICH:
        console.print(f"[green]{msg}[/green]")
    else:
        print(msg)


def print_warn(msg: str) -> None:
    if HAS_RICH:
        console.print(f"[yellow]{msg}[/yellow]")
    else:
        print(f"WARNING: {msg}")


def print_err(msg: str) -> None:
    if HAS_RICH:
        console.print(f"[bold red]{msg}[/bold red]")
    else:
        print(f"ERROR: {msg}", file=sys.stderr)


def format_val(val: Any) -> str:
    if isinstance(val, bool):
        return "yes" if val else "no"
    if val == "" or val is None:
        return "(auto / empty)"
    s = str(val)
    return s if len(s) <= 68 else s[:65] + "..."


def parse_input(raw: str, typ: str, current: Any) -> Any:
    if typ == "bool":
        low = raw.strip().lower()
        if low in ("", "toggle"):
            return not bool(current)
        if low in ("y", "yes", "true", "1", "on"):
            return True
        if low in ("n", "no", "false", "0", "off"):
            return False
        raise ValueError("Enter y/n (or Enter to toggle)")
    if raw == "-":
        return "" if typ == "str" else current
    if raw == "":
        return current
    if typ == "int":
        return int(raw)
    if typ == "float":
        return float(raw)
    return raw


def render_form(title: str, cfg: dict[str, Any], keys: list[str], extra_note: str = "") -> None:
    if HAS_RICH:
        table = Table(title=title, box=box.SIMPLE_HEAVY, show_lines=False)
        table.add_column("#", style="bold cyan", width=3, justify="right")
        table.add_column("Setting", style="bold")
        table.add_column("Value", style="green")
        table.add_column("Guidance", style="dim")
        for i, k in enumerate(keys, 1):
            label, _, hint = FIELD_META[k]
            table.add_row(str(i), label, format_val(cfg.get(k)), hint)
        console.print(table)
        if extra_note:
            console.print(f"[dim]{extra_note}[/dim]")
    else:
        print(f"\n--- {title} ---")
        for i, k in enumerate(keys, 1):
            label, _, hint = FIELD_META[k]
            print(f"  {i:2d}. {label:20s} = {format_val(cfg.get(k)):35s}  # {hint}")
        if extra_note:
            print(extra_note)


def run_form(
    title: str,
    cfg: dict[str, Any],
    keys: list[str],
    *,
    allow_run: bool = True,
    run_label: str = "Run",
    extra_note: str = "",
) -> tuple[bool, dict[str, Any]]:
    """Interactive form. Returns (should_run, updated_values)."""
    draft = copy.deepcopy(cfg)
    while True:
        render_form(title, draft, keys, extra_note=extra_note)
        if allow_run:
            prompt = f"Field # to edit | [Enter/r] {run_label} | [s] Save to config.json | [b] Back: "
        else:
            prompt = "Field # to edit | [s] Save to config.json | [b] Back: "
        try:
            choice = input(prompt).strip().lower()
        except (EOFError, KeyboardInterrupt):
            print()
            return False, draft

        if choice in ("b", "back", "q"):
            return False, draft
        if choice in ("s", "save"):
            cfg.update(draft)
            save_config(cfg)
            print_info(f"Saved settings to {CONFIG_PATH.name}")
            if not allow_run:
                continue
            continue
        if allow_run and choice in ("", "r", "run"):
            cfg.update(draft)
            save_config(cfg)
            return True, draft
        if choice.isdigit():
            idx = int(choice) - 1
            if 0 <= idx < len(keys):
                key = keys[idx]
                label, typ, hint = FIELD_META[key]
                cur = draft.get(key)
                if typ == "bool":
                    draft[key] = not bool(cur)
                    print_info(f"Toggled {label} -> {format_val(draft[key])}")
                else:
                    print(f"  {label} ({hint})")
                    print(f"  Current: {cur!r}  (Enter = keep, '-' = clear)")
                    try:
                        raw = input("  New value: ").strip()
                        new_val = parse_input(raw, typ, cur)
                        draft[key] = new_val
                        # Convenience: when changing project_name, offer to sync paths/prefix
                        if key == "project_name" and new_val and new_val != cur:
                            sync = input(
                                f"  Update output_dir, export_prefix, and infer_lora to '{new_val}'? [Y/n]: "
                            ).strip().lower()
                            if sync in ("", "y", "yes"):
                                draft["output_dir"] = f"./output/{new_val}"
                                draft["export_prefix"] = new_val
                                draft["infer_lora"] = f"./output/{new_val}"
                                draft["infer_output"] = f"./output/{new_val}/sample.png"
                    except ValueError as e:
                        print_err(str(e))
                    except (EOFError, KeyboardInterrupt):
                        print()
                continue
        print_warn("Invalid option — enter a field number, 'r', 's', or 'b'.")


def exec_cmd(cmd: list[str], env_overrides: dict[str, str] | None = None) -> int:
    env = os.environ.copy()
    if env_overrides:
        env.update(env_overrides)
    rendered = " ".join(shlex.quote(c) for c in cmd)
    if env_overrides:
        prefix = " ".join(f"{k}={shlex.quote(v)}" for k, v in env_overrides.items())
        print_info(f"\n> {prefix} {rendered}\n")
    else:
        print_info(f"\n> {rendered}\n")
    try:
        proc = subprocess.run(cmd, cwd=str(ROOT), env=env)
        if proc.returncode == 0:
            print_info("\nDone (exit 0).")
        else:
            print_err(f"\nCommand exited with code {proc.returncode}.")
        return proc.returncode
    except KeyboardInterrupt:
        print_warn("\nInterrupted by user.")
        return 130


def action_auto_caption(cfg: dict[str, Any]) -> None:
    keys = [
        "dataset_dir",
        "vlm_url",
        "vlm_model",
        "vlm_format",
        "trigger_word",
        "vlm_max_tokens",
        "vlm_overwrite",
        "vlm_make_metadata",
    ]
    go, d = run_form("Auto-Caption Dataset (Local VLM)", cfg, keys, run_label="Start Captioning")
    if not go:
        return
    cmd = [
        sys.executable,
        str(ROOT / "auto_caption.py"),
        str(d["dataset_dir"]),
        "--url",
        str(d["vlm_url"]),
        "--format",
        str(d["vlm_format"]),
        "--max-tokens",
        str(d["vlm_max_tokens"]),
    ]
    if d.get("vlm_model"):
        cmd += ["--model", str(d["vlm_model"])]
    if d.get("trigger_word"):
        cmd += ["--trigger", str(d["trigger_word"])]
    if d.get("vlm_overwrite"):
        cmd += ["--overwrite"]
    if d.get("vlm_make_metadata"):
        cmd += ["--make-metadata"]
    exec_cmd(cmd)


def action_make_metadata(cfg: dict[str, Any]) -> None:
    keys = ["dataset_dir", "trigger_word", "instance_prompt"]
    go, d = run_form(
        "Build metadata.jsonl from .txt Captions",
        cfg,
        keys,
        run_label="Build metadata.jsonl",
        extra_note="Moves .txt files into .txt_backup/ so Hugging Face datasets loads as imagefolder.",
    )
    if not go:
        return
    cmd = [sys.executable, str(ROOT / "make_metadata.py"), str(d["dataset_dir"])]
    if d.get("instance_prompt"):
        cmd += ["--default-caption", str(d["instance_prompt"])]
    exec_cmd(cmd)


def action_train(cfg: dict[str, Any]) -> None:
    keys = [
        "project_name",
        "dataset_dir",
        "output_dir",
        "model_name",
        "instance_prompt",
        "resolution",
        "max_sequence_length",
        "max_train_steps",
        "checkpointing_steps",
        "rank",
        "lr",
        "lora_layers",
        "training_adapter",
    ]
    go, d = run_form(
        "Train Ideogram 4.6 LoRA",
        cfg,
        keys,
        run_label="Start Training",
        extra_note="Saves config.json automatically before launching ./train.sh.",
    )
    if not go:
        return
    env_overrides = {
        "DATA_DIR": str(d["dataset_dir"]),
        "OUTPUT_DIR": str(d["output_dir"]),
        "INSTANCE_PROMPT": str(d["instance_prompt"]),
        "RESOLUTION": str(d["resolution"]),
        "MAX_SEQUENCE_LENGTH": str(d["max_sequence_length"]),
        "MAX_TRAIN_STEPS": str(d["max_train_steps"]),
        "CHECKPOINTING_STEPS": str(d["checkpointing_steps"]),
        "RANK": str(d["rank"]),
        "LR": str(d["lr"]),
        "LORA_LAYERS": str(d["lora_layers"]),
        "TRAINING_ADAPTER": str(d["training_adapter"]),
    }
    if d.get("model_name"):
        env_overrides["MODEL_NAME"] = str(d["model_name"])
    exec_cmd([str(ROOT / "train.sh")], env_overrides=env_overrides)


def action_export_comfy(cfg: dict[str, Any]) -> None:
    keys = ["output_dir", "comfy_loras_dir", "export_prefix"]
    go, d = run_form(
        "Export Checkpoints to ComfyUI",
        cfg,
        keys,
        run_label="Export & Convert",
        extra_note="Converts all checkpoint-N + final LoRAs to fused-QKV ComfyUI format (<prefix>-<step>.safetensors).",
    )
    if not go:
        return
    if not str(d.get("comfy_loras_dir", "")).strip():
        print_err("comfy_loras_dir is empty — set your ComfyUI models/loras folder first.")
        return
    cmd = [
        str(ROOT / "export_to_comfy.sh"),
        str(d["output_dir"]),
        str(d["comfy_loras_dir"]),
        str(d["export_prefix"]),
    ]
    exec_cmd(cmd)


def action_infer(cfg: dict[str, Any]) -> None:
    keys = [
        "infer_lora",
        "infer_prompt",
        "infer_width",
        "infer_height",
        "infer_steps",
        "infer_guidance",
        "infer_output",
        "model_name",
    ]
    go, d = run_form("Test LoRA Inference", cfg, keys, run_label="Generate Image")
    if not go:
        return
    cmd = [
        str(ROOT / "infer.sh"),
        "--lora",
        str(d["infer_lora"]),
        "--prompt",
        str(d["infer_prompt"]),
        "--width",
        str(d["infer_width"]),
        "--height",
        str(d["infer_height"]),
        "--num-steps",
        str(d["infer_steps"]),
        "--guidance-scale",
        str(d["infer_guidance"]),
        "--output",
        str(d["infer_output"]),
    ]
    env_overrides = {"MODEL_NAME": str(d["model_name"])} if d.get("model_name") else None
    exec_cmd(cmd, env_overrides=env_overrides)


def action_edit_config(cfg: dict[str, Any]) -> None:
    all_keys = list(FIELD_META.keys())
    run_form(
        f"Edit Project Configuration ({CONFIG_PATH.name})",
        cfg,
        all_keys,
        allow_run=False,
        extra_note="Tip: changing 'Project name' offers to sync output_dir, export_prefix, and infer_lora.",
    )


def action_setup(_cfg: dict[str, Any]) -> None:
    confirm = input("Run ./setup.sh to (re)install .venv, PyTorch ROCm 7.1, and patched diffusers? [y/N]: ").strip().lower()
    if confirm in ("y", "yes"):
        exec_cmd([str(ROOT / "setup.sh")])


def main() -> int:
    cfg = load_config()
    while True:
        print_header(
            "ideogram46-lora CLI",
            f"Project: {cfg.get('project_name')} | Dataset: {cfg.get('dataset_dir')} | Config: {CONFIG_PATH.name}",
        )
        menu = [
            ("1", "Auto-Caption Dataset", "Send images to local VLM -> .txt + metadata.jsonl"),
            ("2", "Build metadata.jsonl", "Convert existing .txt captions to HF imagefolder format"),
            ("3", "Train LoRA", "Launch native bf16 training on AMD ROCm (24 GB)"),
            ("4", "Export to ComfyUI", "Batch-convert checkpoints to <prefix>-<step>.safetensors"),
            ("5", "Test LoRA Inference", "Generate a test PNG with a checkpoint or final LoRA"),
            ("6", "Edit Configuration", f"View/edit all settings in {CONFIG_PATH.name}"),
            ("7", "Run Setup", "Install/rebuild .venv + PyTorch ROCm 7.1 + diffusers"),
            ("0", "Exit", ""),
        ]
        if HAS_RICH:
            t = Table(box=box.SIMPLE, show_header=False)
            t.add_column("Key", style="bold cyan", width=3)
            t.add_column("Action", style="bold")
            t.add_column("Description", style="dim")
            for k, name, desc in menu:
                t.add_row(k, name, desc)
            console.print(t)
        else:
            for k, name, desc in menu:
                print(f"  [{k}] {name:22s}  {desc}")

        try:
            choice = input("Select action: ").strip().lower()
        except (EOFError, KeyboardInterrupt):
            print()
            return 0

        if choice in ("0", "q", "exit"):
            return 0
        elif choice == "1":
            action_auto_caption(cfg)
        elif choice == "2":
            action_make_metadata(cfg)
        elif choice == "3":
            action_train(cfg)
        elif choice == "4":
            action_export_comfy(cfg)
        elif choice == "5":
            action_infer(cfg)
        elif choice == "6":
            action_edit_config(cfg)
        elif choice == "7":
            action_setup(cfg)
        else:
            print_warn("Enter 0-7.")


if __name__ == "__main__":
    raise SystemExit(main())
