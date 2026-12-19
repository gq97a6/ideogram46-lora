#!/usr/bin/env python3
"""Batch-convert all Diffusers checkpoints in a training output dir to ComfyUI LoRAs.

Usage:
  ./export_to_comfy.sh <training_output_dir> <comfy_loras_dir> <prefix> [--delete-source]

Example:
  ./export_to_comfy.sh ./output/ideogram46-sks-dog ~/ComfyUI-Shared/models/loras dogs
  -> dogs-250.safetensors, dogs-500.safetensors, dogs-final.safetensors
"""

from __future__ import annotations

import argparse
import re
import sys
from pathlib import Path

from convert_to_comfy import convert


def main() -> int:
    parser = argparse.ArgumentParser(
        description="Convert and export all checkpoints from a training output dir to ComfyUI LoRA format."
    )
    parser.add_argument("output_dir", type=Path, help="Training output directory containing checkpoint-* folders")
    parser.add_argument("comfy_dir", type=Path, help="Destination ComfyUI models/loras directory")
    parser.add_argument("prefix", help="Output filename prefix (e.g. 'dogs' -> dogs-200.safetensors)")
    parser.add_argument(
        "--no-final",
        action="store_true",
        help="Skip converting the top-level pytorch_lora_weights.safetensors (<prefix>-final.safetensors)",
    )
    parser.add_argument(
        "--delete-source",
        action="store_true",
        help="Remove each source pytorch_lora_weights.safetensors after successful conversion",
    )
    args = parser.parse_args()

    output_dir = args.output_dir.expanduser().resolve()
    comfy_dir = args.comfy_dir.expanduser().resolve()

    if not output_dir.is_dir():
        print(f"Error: output_dir not found: {output_dir}", file=sys.stderr)
        return 1

    comfy_dir.mkdir(parents=True, exist_ok=True)

    ckpt_re = re.compile(r"^checkpoint-(\d+)$")
    jobs: list[tuple[int, Path, Path]] = []

    for child in output_dir.iterdir():
        if not child.is_dir():
            continue
        m = ckpt_re.match(child.name)
        if not m:
            continue
        src = child / "pytorch_lora_weights.safetensors"
        if src.is_file():
            step = int(m.group(1))
            dst = comfy_dir / f"{args.prefix}-{step}.safetensors"
            jobs.append((step, src, dst))

    jobs.sort(key=lambda item: item[0])

    if not args.no_final:
        final_src = output_dir / "pytorch_lora_weights.safetensors"
        if final_src.is_file():
            jobs.append((sys.maxsize, final_src, comfy_dir / f"{args.prefix}-final.safetensors"))

    if not jobs:
        print(f"No pytorch_lora_weights.safetensors found in {output_dir}", file=sys.stderr)
        return 1

    for _, src, dst in jobs:
        convert(src, dst)
        if args.delete_source:
            src.unlink()

    print(f"Exported {len(jobs)} LoRA(s) to {comfy_dir}")
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
