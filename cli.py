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
    secondary="#71717A",
    accent="#FF8F00",
    foreground="#FAFAFA",
    background="#0E0E10",
    surface="#18181B",
    panel="#222226",
    success="#4ADE80",
    warning="#FACC15",
    error="#F87171",
    dark=True,
)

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

# key -> (label, type, hint)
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
    "vlm_url": ("VLM API URL", "str", "OpenAI-compatible endpoint (LM Studio: http://localhost:1234/v1)"),
    "vlm_model": ("VLM model ID", "str", "Empty = auto-detect first loaded model from /v1/models"),
    "vlm_format": ("Caption format", "str", "'json' (Ideogram 4.6 schema) or 'text'"),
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
            "vlm_max_tokens",
            "vlm_overwrite",
            "vlm_make_metadata",
        ],
    ),
    (
        "metadata",
        "Build metadata.jsonl",
        "Build metadata.jsonl",
        ["dataset_dir", "trigger_word", "instance_prompt"],
    ),
    (
        "export",
        "Export to ComfyUI",
        "Export & Convert",
        ["output_dir", "comfy_loras_dir", "export_prefix"],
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
            "model_name",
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
]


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
    return base


def save_config(cfg: dict[str, Any]) -> None:
    tmp = CONFIG_PATH.with_suffix(".json.tmp")
    tmp.write_text(json.dumps(cfg, indent=2, ensure_ascii=False) + "\n", encoding="utf-8")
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
        if cfg.get("model_name"):
            env["MODEL_NAME"] = str(cfg["model_name"])
        return [str(ROOT / "train.sh")], env

    if section_id == "caption":
        cmd = [
            sys.executable,
            str(ROOT / "auto_caption.py"),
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
        if cfg.get("vlm_overwrite"):
            cmd += ["--overwrite"]
        if cfg.get("vlm_make_metadata"):
            cmd += ["--make-metadata"]
        return cmd, None

    if section_id == "metadata":
        cmd = [sys.executable, str(ROOT / "make_metadata.py"), str(cfg["dataset_dir"])]
        if cfg.get("instance_prompt"):
            cmd += ["--default-caption", str(cfg["instance_prompt"])]
        return cmd, None

    if section_id == "export":
        if not str(cfg.get("comfy_loras_dir", "")).strip():
            return None
        return [
            str(ROOT / "export_to_comfy.sh"),
            str(cfg["output_dir"]),
            str(cfg["comfy_loras_dir"]),
            str(cfg["export_prefix"]),
        ], None

    if section_id == "infer":
        cmd = [
            str(ROOT / "infer.sh"),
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
        env = {"MODEL_NAME": str(cfg["model_name"])} if cfg.get("model_name") else None
        return cmd, env

    if section_id == "setup":
        return [str(ROOT / "setup.sh")], None

    return None


class IdeogramApp(App):
    TITLE = "ideogram46-lora"
    SUB_TITLE = "config.json (live-saved)"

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
        border-right: solid #323238;
        padding: 1 0;
    }
    #sidebar ListItem {
        padding: 1 2;
        height: auto;
        align: left middle;
        background: transparent;
    }
    #sidebar ListItem.--highlight {
        background: #FF8F00;
        color: #0E0E10;
        text-style: bold;
    }
    #form-pane {
        width: 1fr;
        background: $background;
        padding: 1 2;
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
        color: #9A9AA3;
        margin-bottom: 0;
    }
    Input {
        background: $surface;
        border: solid #323238;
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
        color: #0E0E10;
        text-style: bold;
        border: none;
    }
    #run-btn:hover, #run-btn:focus {
        background: #FFA733;
        color: #0E0E10;
    }
    #status-bar {
        height: 1;
        padding: 0 2;
        background: $surface;
        color: $success;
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
        yield Static(f"Loaded {CONFIG_PATH.name} (edits save live to disk)", id="status-bar")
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
        bar = self.query_one("#status-bar", Static)
        bar.update(msg)
        bar.styles.color = "red" if error else "green"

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
        else:
            for key in keys:
                label, typ, hint = FIELD_META[key]
                val = self.cfg.get(key, "")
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
                        Input(value="" if val is None else str(val), id=f"field-{key}"),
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
        else:
            run_btn = self.query_one("#run-btn", Button)
            if run_btn.display:
                run_btn.focus()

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
        if self.focused is sidebar:
            sidebar.action_cursor_down()
        else:
            self.screen.focus_next()

    def action_nav_up(self) -> None:
        sidebar = self.query_one("#sidebar", ListView)
        if self.focused is sidebar:
            sidebar.action_cursor_up()
        else:
            self.screen.focus_previous()

    def action_run_current(self) -> None:
        built = build_command(self.current_section, self.cfg)
        if built is None:
            if self.current_section == "export":
                self._set_status("Set 'ComfyUI LoRAs dir' before exporting.", error=True)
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
