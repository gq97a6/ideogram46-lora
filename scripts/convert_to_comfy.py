#!/usr/bin/env python3
"""Convert a Diffusers Ideogram 4.6 LoRA (.safetensors) to ComfyUI format.

Diffusers saves:
  transformer.layers.N.attention.{to_q,to_k,to_v,to_out.0}.lora_{A,B}.weight
  transformer.layers.N.feed_forward.{w1,w2,w3}.lora_{A,B}.weight
  transformer.layers.N.adaln_modulation.lora_{A,B}.weight

ComfyUI (ideogram_4.6_int8_convrot / ideogram4) expects:
  diffusion_model.layers.N.attention.{qkv,o}.lora_{A,B}.weight
  diffusion_model.layers.N.feed_forward.{w1,w2,w3}.lora_{A,B}.weight
  diffusion_model.layers.N.adaln_modulation.lora_{A,B}.weight

Usage:
  .venv/bin/python convert_to_comfy.py input.safetensors output_comfy.safetensors
"""

from __future__ import annotations

import argparse
import re
from pathlib import Path

import torch
from safetensors.torch import load_file, save_file


def convert(in_path: Path, out_path: Path) -> None:
    sd = load_file(str(in_path))
    out: dict[str, torch.Tensor] = {}

    qkv_groups: dict[str, dict[str, torch.Tensor]] = {}
    qkv_re = re.compile(r"^transformer\.(layers\.\d+\.attention)\.(to_[qkv])\.(lora_[AB]\.weight)$")

    for k, v in sd.items():
        m = qkv_re.match(k)
        if m:
            layer_attn, proj, ab = m.groups()
            qkv_groups.setdefault(layer_attn, {})[f"{proj}.{ab}"] = v
            continue

        new_k = k
        if new_k.startswith("transformer."):
            new_k = "diffusion_model." + new_k[len("transformer."):]
        new_k = new_k.replace(".attention.to_out.0.", ".attention.o.")
        out[new_k] = v.contiguous()

    expected_qkv = (
        "to_q.lora_A.weight",
        "to_k.lora_A.weight",
        "to_v.lora_A.weight",
        "to_q.lora_B.weight",
        "to_k.lora_B.weight",
        "to_v.lora_B.weight",
    )
    for layer_attn, parts in sorted(qkv_groups.items()):
        missing = [k for k in expected_qkv if k not in parts]
        if missing:
            raise ValueError(
                f"Incomplete QKV LoRA tensors in '{layer_attn}': missing {missing}. "
                "ComfyUI fused-QKV conversion requires all three of to_q, to_k, and to_v."
            )
        aq, ak, av = parts["to_q.lora_A.weight"], parts["to_k.lora_A.weight"], parts["to_v.lora_A.weight"]
        bq, bk, bv = parts["to_q.lora_B.weight"], parts["to_k.lora_B.weight"], parts["to_v.lora_B.weight"]

        # Mathematically exact block-diagonal fusion:
        # B_qkv @ A_qkv @ x == cat([B_q @ A_q @ x, B_k @ A_k @ x, B_v @ A_v @ x])
        a_qkv = torch.cat([aq, ak, av], dim=0).contiguous()
        b_qkv = torch.block_diag(bq, bk, bv).contiguous()

        out[f"diffusion_model.{layer_attn}.qkv.lora_A.weight"] = a_qkv
        out[f"diffusion_model.{layer_attn}.qkv.lora_B.weight"] = b_qkv

    out_path.parent.mkdir(parents=True, exist_ok=True)
    save_file(out, str(out_path))
    print(f"Converted {len(sd)} Diffusers tensors -> {len(out)} ComfyUI tensors: {out_path}")


def main() -> int:
    parser = argparse.ArgumentParser(description="Convert Diffusers Ideogram 4.6 LoRA to ComfyUI format.")
    parser.add_argument("input", type=Path, help="Input Diffusers pytorch_lora_weights.safetensors")
    parser.add_argument("output", type=Path, help="Output ComfyUI .safetensors path")
    args = parser.parse_args()
    convert(args.input, args.output)
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
