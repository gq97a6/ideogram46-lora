#!/usr/bin/env python3
"""Queue a full Cartesian product (prompts x seeds x strengths x loras) to ComfyUI's API.

Export your workflow in ComfyUI via: Settings -> Dev Mode -> File -> Export (API).

Examples:
  ./comfy_matrix.py workflow_api.json \
    --loras "dogs-200.safetensors,dogs-400.safetensors,dogs-600.safetensors,dogs-800.safetensors" \
    --strengths "0.7,1.0,1.3,1.5" \
    --seeds "42,100" \
    --prompts "a photo of sks_dog|a photo of sks_dog on a beach"

  # Or pass a text file (one prompt per line) to --prompts-file
  ./comfy_matrix.py workflow_api.json --loras "dogs-200.safetensors,dogs-600.safetensors" \
    --strengths "1.0,1.3" --seeds "42" --prompts-file prompts.txt --dry-run
"""

from __future__ import annotations

import argparse
import copy
import itertools
import json
import sys
import urllib.error
import urllib.request
from pathlib import Path
from typing import Any


def find_node_id(workflow: dict[str, Any], override: str, matchers: list[tuple[str | None, str]]) -> tuple[str, str]:
    if override:
        if override not in workflow:
            raise ValueError(f"Node ID '{override}' not found in workflow.")
        inputs = workflow[override].get("inputs") or {}
        for _, key in matchers:
            if key in inputs:
                return override, key
        raise ValueError(f"Node '{override}' does not have any expected input keys: {[k for _, k in matchers]}")

    for cls_hint, key in matchers:
        for nid, node in workflow.items():
            if not isinstance(node, dict):
                continue
            cls_type = str(node.get("class_type", "")).lower()
            if cls_hint and cls_hint not in cls_type:
                continue
            inputs = node.get("inputs") or {}
            # Skip linked inputs (list like ["12", 0]) when looking for editable scalar inputs
            if key in inputs and not isinstance(inputs[key], list):
                return nid, key
    raise ValueError(f"Could not auto-detect node for {matchers}. Pass an explicit node ID override.")


def post_prompt(comfy_url: str, workflow: dict[str, Any], timeout: int) -> str:
    payload = json.dumps({"prompt": workflow}).encode("utf-8")
    req = urllib.request.Request(
        f"{comfy_url.rstrip('/')}/prompt",
        data=payload,
        headers={"Content-Type": "application/json"},
    )
    with urllib.request.urlopen(req, timeout=timeout) as resp:
        data = json.loads(resp.read().decode("utf-8"))
        return str(data.get("prompt_id", "ok"))


def parse_csv(raw: str) -> list[str]:
    return [x.strip() for x in raw.split(",") if x.strip()]


def parse_prompts(prompts_arg: str, prompts_file: Path | None) -> list[str]:
    items: list[str] = []
    if prompts_file is not None:
        p = prompts_file.expanduser().resolve()
        if not p.is_file():
            raise ValueError(f"Prompts file not found: {p}")
        for line in p.read_text(encoding="utf-8").splitlines():
            s = line.strip()
            if s and not s.startswith("#"):
                items.append(s)
    if prompts_arg.strip():
        items.extend(s.strip() for s in prompts_arg.split("|") if s.strip())
    return items


def main() -> int:
    parser = argparse.ArgumentParser(
        description="Queue a crossed matrix (prompts x seeds x strengths x loras) to ComfyUI."
    )
    parser.add_argument("workflow", type=Path, help="ComfyUI API workflow JSON (File -> Export (API))")
    parser.add_argument("--url", default="http://127.0.0.1:8188", help="ComfyUI server URL (default: http://127.0.0.1:8188)")
    parser.add_argument("--prompts", default="", help="Prompts separated by '|' (leave empty to keep workflow prompt)")
    parser.add_argument("--prompts-file", type=Path, default=None, help="Optional file with one prompt per line")
    parser.add_argument("--seeds", default="", help="Comma-separated seeds (e.g. 42,100,999; empty = keep workflow seed)")
    parser.add_argument("--strengths", default="", help="Comma-separated LoRA model strengths (e.g. 0.7,1.0,1.3,1.5)")
    parser.add_argument("--loras", default="", help="Comma-separated LoRA filenames as listed in ComfyUI")
    parser.add_argument("--lora-node", default="", help="Optional explicit node ID for LoRA loader")
    parser.add_argument("--seed-node", default="", help="Optional explicit node ID for seed/noise")
    parser.add_argument("--prompt-node", default="", help="Optional explicit node ID for prompt text")
    parser.add_argument("--timeout", type=int, default=30, help="HTTP timeout in seconds (default: 30)")
    parser.add_argument("--dry-run", action="store_true", help="Print detected nodes and matrix without queueing")
    args = parser.parse_args()

    wf_path = args.workflow.expanduser().resolve()
    if not wf_path.is_file():
        print(f"Error: workflow file not found: {wf_path}", file=sys.stderr)
        return 1

    try:
        base_wf = json.loads(wf_path.read_text(encoding="utf-8"))
        if not isinstance(base_wf, dict):
            raise ValueError("invalid ComfyUI API workflow JSON (use File -> Export (API)).")

        prompts = parse_prompts(args.prompts, args.prompts_file)
        seeds = [int(s) for s in parse_csv(args.seeds)] if args.seeds.strip() else []
        strengths = [float(s) for s in parse_csv(args.strengths)] if args.strengths.strip() else []
        loras = parse_csv(args.loras) if args.loras.strip() else []
    except (ValueError, json.JSONDecodeError) as e:
        print(f"Error: {e}", file=sys.stderr)
        return 1

    prompt_target = None
    seed_target = None
    lora_name_target = None
    lora_str_target = None

    try:
        if prompts:
            # First check if CLIPTextEncode.text is wired to a string/multiline node (e.g. Text (Multiline))
            if not args.prompt_node:
                for nid, node in base_wf.items():
                    if isinstance(node, dict) and "cliptextencode" in str(node.get("class_type", "")).lower():
                        t_in = (node.get("inputs") or {}).get("text")
                        if isinstance(t_in, list) and len(t_in) >= 1 and str(t_in[0]) in base_wf:
                            src_id = str(t_in[0])
                            src_inputs = base_wf[src_id].get("inputs") or {}
                            for k in ("value", "text", "string", "prompt", "high_level_description"):
                                if k in src_inputs and not isinstance(src_inputs[k], list):
                                    prompt_target = (src_id, k)
                                    break
                            if prompt_target:
                                break
            if prompt_target is None:
                prompt_target = find_node_id(
                    base_wf,
                    args.prompt_node,
                    [
                        ("prompt", "high_level_description"),
                        ("cliptextencode", "text"),
                        ("multiline", "value"),
                        ("string", "value"),
                        (None, "high_level_description"),
                        (None, "text"),
                        (None, "prompt"),
                        (None, "value"),
                    ],
                )
        if seeds:
            seed_target = find_node_id(
                base_wf,
                args.seed_node,
                [("noise", "noise_seed"), ("sampler", "seed"), (None, "noise_seed"), (None, "seed")],
            )
        if loras:
            lora_name_target = find_node_id(
                base_wf,
                args.lora_node,
                [("lora", "lora_name"), (None, "lora_name")],
            )
        if strengths:
            lora_str_target = find_node_id(
                base_wf,
                args.lora_node,
                [("lora", "strength_model"), (None, "strength_model")],
            )
    except ValueError as e:
        print(f"Error: {e}", file=sys.stderr)
        return 1

    p_list = prompts or [None]
    s_list = seeds or [None]
    st_list = strengths or [None]
    l_list = loras or [None]

    combos = list(itertools.product(l_list, st_list, s_list, p_list))
    print(
        f"Matrix: {len(l_list)} lora(s) x {len(st_list)} strength(s) x {len(s_list)} seed(s) x {len(p_list)} prompt(s) "
        f"= {len(combos)} job(s)"
    )
    if lora_name_target:
        print(f"  LoRA node:     #{lora_name_target[0]} ({lora_name_target[1]})")
    if lora_str_target:
        print(f"  Strength node: #{lora_str_target[0]} ({lora_str_target[1]})")
    if seed_target:
        print(f"  Seed node:     #{seed_target[0]} ({seed_target[1]})")
    if prompt_target:
        print(f"  Prompt node:   #{prompt_target[0]} ({prompt_target[1]})")

    if args.dry_run:
        for i, (lora, strength, seed, prompt) in enumerate(combos[:10], 1):
            p_short = (prompt[:45] + "...") if prompt and len(prompt) > 48 else prompt
            print(f"  [{i}/{len(combos)}] lora={lora} strength={strength} seed={seed} prompt={p_short}")
        if len(combos) > 10:
            print(f"  ... ({len(combos) - 10} more)")
        return 0

    queued = 0
    for i, (lora, strength, seed, prompt) in enumerate(combos, 1):
        wf = copy.deepcopy(base_wf)
        if lora is not None and lora_name_target:
            wf[lora_name_target[0]]["inputs"][lora_name_target[1]] = lora
        if strength is not None and lora_str_target:
            wf[lora_str_target[0]]["inputs"][lora_str_target[1]] = strength
        if seed is not None and seed_target:
            wf[seed_target[0]]["inputs"][seed_target[1]] = seed
        if prompt is not None and prompt_target:
            wf[prompt_target[0]]["inputs"][prompt_target[1]] = prompt

        try:
            pid = post_prompt(args.url, wf, args.timeout)
            queued += 1
            print(f"[{i}/{len(combos)}] queued {pid} | lora={lora} str={strength} seed={seed}")
        except urllib.error.HTTPError as e:
            body = ""
            try:
                body = e.read().decode("utf-8", errors="replace")
            except Exception:
                pass
            print(f"ComfyUI rejected job #{i} (HTTP {e.code}): {body or e}", file=sys.stderr)
            return 1
        except urllib.error.URLError as e:
            print(f"Error connecting to ComfyUI at {args.url}: {e}", file=sys.stderr)
            return 1

    print(f"Queued {queued}/{len(combos)} job(s) to {args.url}")
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
