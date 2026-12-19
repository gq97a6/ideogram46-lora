#!/usr/bin/env python3
"""Bucket ComfyUI-generated PNGs into nested folders by 1-4 embedded workflow parameters.

Reads ComfyUI's embedded PNG `prompt` metadata chunk (does not inspect image pixels).

Examples:
  ./bucket_comfy_images.py /path/to/comfy_outputs --params lora,strength
  ./bucket_comfy_images.py /path/to/comfy_outputs --params lora,strength,steps,seed --mode move
  ./bucket_comfy_images.py /path/to/comfy_outputs --params lora,strength --grid
"""

from __future__ import annotations

import argparse
import json
import os
import re
import shutil
import sys
from pathlib import Path
from typing import Any

from PIL import Image, ImageDraw

# Aliases map friendly names -> list of (class_type_substring_or_None, input_key)
PARAM_ALIASES: dict[str, list[tuple[str | None, str]]] = {
    "lora": [("lora", "lora_name"), (None, "lora_name")],
    "lora_name": [("lora", "lora_name"), (None, "lora_name")],
    "strength": [("lora", "strength_model"), (None, "strength_model")],
    "strength_model": [("lora", "strength_model"), (None, "strength_model")],
    "strength_clip": [("lora", "strength_clip"), (None, "strength_clip")],
    "steps": [("scheduler", "steps"), ("sampler", "steps"), (None, "steps")],
    "seed": [("noise", "noise_seed"), ("sampler", "seed"), (None, "noise_seed"), (None, "seed")],
    "noise_seed": [("noise", "noise_seed"), (None, "noise_seed")],
    "cfg": [("sampler", "cfg"), ("guider", "cfg"), (None, "cfg")],
    "guidance": [("guider", "guidance"), (None, "guidance"), (None, "cfg")],
    "sampler": [("sampler", "sampler_name"), (None, "sampler_name")],
    "sampler_name": [("sampler", "sampler_name"), (None, "sampler_name")],
    "mu": [("scheduler", "mu"), (None, "mu")],
    "std": [("scheduler", "std"), (None, "std")],
    "alpha": [("scheduler", "alpha"), (None, "alpha")],
    "width": [("latent", "width"), ("resolution", "width"), (None, "width")],
    "height": [("latent", "height"), ("resolution", "height"), (None, "height")],
    "model": [("unet", "unet_name"), ("checkpoint", "ckpt_name"), (None, "unet_name"), (None, "ckpt_name")],
    "unet": [(None, "unet_name")],
}


def read_comfy_prompt(png_path: Path) -> dict[str, Any] | None:
    try:
        with Image.open(png_path) as img:
            raw = img.info.get("prompt")
    except Exception:
        return None
    if not raw:
        return None
    try:
        data = json.loads(raw)
        return data if isinstance(data, dict) else None
    except json.JSONDecodeError:
        return None


def _is_scalar(val: Any) -> bool:
    return isinstance(val, (str, int, float, bool))


def extract_param(prompt_graph: dict[str, Any], param: str) -> str:
    p = param.strip().lower()
    if p == "resolution":
        w = extract_param(prompt_graph, "width")
        h = extract_param(prompt_graph, "height")
        return f"{w}x{h}" if w != "none" and h != "none" else "none"

    candidates = PARAM_ALIASES.get(p, [(None, param.strip())])
    nodes = list(prompt_graph.values())

    for cls_hint, key in candidates:
        for node in nodes:
            if not isinstance(node, dict):
                continue
            cls_type = str(node.get("class_type", "")).lower()
            if cls_hint and cls_hint not in cls_type:
                continue
            inputs = node.get("inputs") or {}
            if key in inputs and _is_scalar(inputs[key]):
                val = inputs[key]
                if p in ("lora", "lora_name", "model", "unet"):
                    val = Path(str(val)).stem
                elif isinstance(val, float):
                    val = f"{val:g}"
                return str(val)

    return "none"


def sanitize_segment(text: str) -> str:
    s = re.sub(r"[^\w.\-+]+", "_", text.strip())
    return s.strip("_") or "none"


def sort_key(val: str) -> tuple[int, float | str]:
    try:
        return (0, float(val))
    except ValueError:
        return (1, val.lower())


def build_xy_grid(
    records: list[tuple[Path, str, str]],
    x_name: str,
    y_name: str,
    out_path: Path,
    cell_size: int = 384,
) -> None:
    xs = sorted({r[1] for r in records}, key=sort_key)
    ys = sorted({r[2] for r in records}, key=sort_key)
    lookup: dict[tuple[str, str], Path] = {}
    for path, xv, yv in records:
        lookup.setdefault((xv, yv), path)

    pad = 8
    header_h = 34
    label_w = 180
    grid_w = label_w + len(xs) * (cell_size + pad) + pad
    grid_h = header_h + len(ys) * (cell_size + pad) + pad

    canvas = Image.new("RGB", (grid_w, grid_h), (14, 14, 14))
    draw = ImageDraw.Draw(canvas)

    for ci, xv in enumerate(xs):
        x0 = label_w + pad + ci * (cell_size + pad)
        draw.text((x0 + 4, 10), f"{x_name}={xv}", fill=(255, 143, 0))

    for ri, yv in enumerate(ys):
        y0 = header_h + pad + ri * (cell_size + pad)
        draw.text((8, y0 + cell_size // 2 - 6), f"{y_name}={yv}", fill=(250, 250, 250))
        for ci, xv in enumerate(xs):
            p = lookup.get((xv, yv))
            if not p:
                continue
            x0 = label_w + pad + ci * (cell_size + pad)
            with Image.open(p) as im:
                thumb = im.convert("RGB")
                thumb.thumbnail((cell_size, cell_size))
                ox = x0 + (cell_size - thumb.width) // 2
                oy = y0 + (cell_size - thumb.height) // 2
                canvas.paste(thumb, (ox, oy))

    canvas.save(out_path)
    print(f"Wrote X/Y grid ({len(xs)}x{len(ys)}): {out_path}")


def main() -> int:
    parser = argparse.ArgumentParser(
        description="Bucket ComfyUI PNGs by 1-4 embedded workflow parameters."
    )
    parser.add_argument("images_dir", type=Path, help="Folder containing ComfyUI PNG images")
    parser.add_argument(
        "--params",
        required=True,
        help="1-4 comma-separated params to bucket by (e.g. lora,strength or lora,strength,steps,seed)",
    )
    parser.add_argument(
        "--output-dir",
        type=Path,
        default=None,
        help="Output directory (default: <images_dir>/bucketed)",
    )
    parser.add_argument(
        "--mode",
        choices=("copy", "move", "symlink"),
        default="copy",
        help="How to place images into bucket folders (default: copy)",
    )
    parser.add_argument(
        "--grid",
        action="store_true",
        help="When 2 params are given, also generate a labeled X/Y comparison grid.png",
    )
    parser.add_argument("--cell-size", type=int, default=384, help="Grid thumbnail size in px (default: 384)")
    args = parser.parse_args()

    params = [p.strip() for p in args.params.split(",") if p.strip()]
    if not (1 <= len(params) <= 4):
        print("Error: --params must specify between 1 and 4 parameters.", file=sys.stderr)
        return 1

    images_dir = args.images_dir.expanduser().resolve()
    if not images_dir.is_dir():
        print(f"Error: directory not found: {images_dir}", file=sys.stderr)
        return 1

    out_dir = (args.output_dir or (images_dir / "bucketed")).expanduser().resolve()
    out_dir.mkdir(parents=True, exist_ok=True)

    pngs = sorted(p for p in images_dir.iterdir() if p.is_file() and p.suffix.lower() == ".png")
    if not pngs:
        print(f"No .png files found in {images_dir}", file=sys.stderr)
        return 1

    processed = 0
    skipped = 0
    grid_records: list[tuple[Path, str, str]] = []

    for png in pngs:
        graph = read_comfy_prompt(png)
        if graph is None:
            skipped += 1
            continue

        vals = [extract_param(graph, p) for p in params]
        rel_parts = [f"{sanitize_segment(p)}={sanitize_segment(v)}" for p, v in zip(params, vals)]
        target_dir = out_dir.joinpath(*rel_parts)
        target_dir.mkdir(parents=True, exist_ok=True)
        dst = target_dir / png.name

        if args.mode == "copy":
            shutil.copy2(png, dst)
        elif args.mode == "move":
            shutil.move(str(png), str(dst))
        elif args.mode == "symlink":
            if dst.exists() or dst.is_symlink():
                dst.unlink()
            os.symlink(png, dst)

        processed += 1
        if len(params) == 2:
            grid_records.append((dst, vals[0], vals[1]))

    print(f"Bucketed {processed} PNG(s) into {out_dir} by {', '.join(params)} ({skipped} skipped without metadata)")

    if args.grid:
        if len(params) != 2:
            print("Note: --grid requires exactly 2 params (skipping grid).", file=sys.stderr)
        elif grid_records:
            build_xy_grid(grid_records, params[0], params[1], out_dir / "grid.png", cell_size=args.cell_size)

    return 0


if __name__ == "__main__":
    raise SystemExit(main())
