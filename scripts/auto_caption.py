#!/usr/bin/env python3
"""Auto-caption a dataset folder using a local OpenAI-compatible Vision LLM endpoint
(LM Studio, Ollama, llama.cpp server, vLLM, etc.).

Writes one .txt sidecar file per image (resumable: skips existing .txt unless --overwrite),
and can optionally build metadata.jsonl directly via --make-metadata.

Examples:
  ./auto_caption.py /path/to/dataset
  ./auto_caption.py /path/to/dataset --trigger sks_dog --make-metadata
  ./auto_caption.py /path/to/dataset --format text --url http://localhost:11434/v1
"""

from __future__ import annotations

import argparse
import base64
import json
import mimetypes
import os
import re
import subprocess
import sys
import urllib.error
import urllib.request
from pathlib import Path

IMAGE_EXTS = {".png", ".jpg", ".jpeg", ".webp", ".bmp"}

DEFAULT_JSON_PROMPT = (
    "Describe this image accurately and objectively as a single compact JSON object matching "
    "Ideogram 4.6's caption schema with these keys: "
    '{"high_level_description": "", "style_description": "", '
    '"compositional_deconstruction": {"background": "", "elements": [{"type": "obj", "desc": ""}]}}. '
    "Explicitly describe the subject, pose, framing, camera angle, lighting, and background color/details. "
    "Keep it concise (under 150 words total). Output ONLY valid JSON, no markdown or commentary."
)

DEFAULT_TEXT_PROMPT = (
    "Describe this image accurately, objectively, and concisely in 2-3 sentences. "
    "Explicitly mention the subject, pose, framing, camera angle, lighting, and background. "
    "Output ONLY the caption text, no preamble or commentary."
)


def http_json(url: str, payload: dict | None, api_key: str, timeout: int) -> dict:
    headers = {"Authorization": f"Bearer {api_key}"}
    data = None
    if payload is not None:
        headers["Content-Type"] = "application/json"
        data = json.dumps(payload).encode("utf-8")
    req = urllib.request.Request(url, data=data, headers=headers)
    with urllib.request.urlopen(req, timeout=timeout) as resp:
        return json.loads(resp.read().decode("utf-8"))


def detect_model(base_url: str, api_key: str, timeout: int) -> str:
    data = http_json(f"{base_url}/models", None, api_key, timeout)
    models = data.get("data") or []
    if not models:
        raise RuntimeError(f"No loaded models reported by {base_url}/models — pass --model explicitly.")
    return models[0]["id"]


def encode_image_data_url(path: Path) -> str:
    mime, _ = mimetypes.guess_type(str(path))
    if not mime:
        mime = "image/jpeg"
    b64 = base64.b64encode(path.read_bytes()).decode("ascii")
    return f"data:{mime};base64,{b64}"


def clean_caption(raw: str, fmt: str) -> str:
    text = raw.strip()
    # Strip <think>...</think> blocks if a reasoning VLM emits them
    text = re.sub(r"<think>.*?</think>", "", text, flags=re.DOTALL).strip()
    # Strip markdown code fences
    fence = re.match(r"^```(?:json)?\s*(.*?)\s*```$", text, flags=re.DOTALL | re.IGNORECASE)
    if fence:
        text = fence.group(1).strip()

    if fmt == "json":
        # If the model already returned valid JSON, compact it; otherwise wrap plain text
        # into Ideogram 4.6's {"high_level_description": "..."} so VLMs like JoyCaption never fail on JSON syntax.
        try:
            obj = json.loads(text)
            if isinstance(obj, dict):
                return json.dumps(obj, ensure_ascii=False, separators=(",", ":"))
        except json.JSONDecodeError:
            pass
        plain = " ".join(text.split())
        return json.dumps({"high_level_description": plain}, ensure_ascii=False, separators=(",", ":"))
    return " ".join(text.split())


def caption_image(
    base_url: str,
    model: str,
    api_key: str,
    image_path: Path,
    prompt: str,
    max_tokens: int,
    temperature: float,
    timeout: int,
    fmt: str,
) -> str:
    payload = {
        "model": model,
        "temperature": temperature,
        "max_tokens": max_tokens,
        "messages": [
            {
                "role": "user",
                "content": [
                    {"type": "text", "text": prompt},
                    {"type": "image_url", "image_url": {"url": encode_image_data_url(image_path)}},
                ],
            }
        ],
    }
    resp = http_json(f"{base_url}/chat/completions", payload, api_key, timeout)
    raw = resp["choices"][0]["message"]["content"]
    return clean_caption(raw, fmt)


def main() -> int:
    parser = argparse.ArgumentParser(
        description="Auto-caption images using a local OpenAI-compatible Vision LLM endpoint."
    )
    parser.add_argument("dataset_dir", type=Path, help="Folder containing images to caption")
    parser.add_argument(
        "--url",
        default=os.environ.get("VLM_API_URL", "http://localhost:1234/v1"),
        help="OpenAI-compatible base URL (default: http://localhost:1234/v1 for LM Studio)",
    )
    parser.add_argument(
        "--model",
        default=os.environ.get("VLM_MODEL", ""),
        help="Model ID (default: auto-detect first loaded model from /v1/models)",
    )
    parser.add_argument(
        "--api-key",
        default=os.environ.get("VLM_API_KEY", "lm-studio"),
        help="API key if required by endpoint (default: lm-studio)",
    )
    parser.add_argument(
        "--format",
        choices=("json", "text"),
        default="json",
        help="Caption format: 'json' (Ideogram 4.6 schema, default) or 'text' (plain sentences)",
    )
    parser.add_argument(
        "--trigger",
        default="",
        help="Optional trigger word to include for the main subject (e.g. sks_dog)",
    )
    parser.add_argument(
        "--prompt",
        default="",
        help="Custom captioning instruction (overrides built-in prompt)",
    )
    parser.add_argument("--max-tokens", type=int, default=220, help="Max output tokens per caption (default: 220)")
    parser.add_argument("--temperature", type=float, default=0.2, help="Sampling temperature (default: 0.2)")
    parser.add_argument("--timeout", type=int, default=120, help="HTTP timeout per image in seconds (default: 120)")
    parser.add_argument("--overwrite", action="store_true", help="Overwrite existing .txt caption files")
    parser.add_argument(
        "--make-metadata",
        action="store_true",
        help="Run make_metadata.py automatically after captioning to build metadata.jsonl",
    )
    args = parser.parse_args()

    dataset_dir = args.dataset_dir.expanduser().resolve()
    if not dataset_dir.is_dir():
        print(f"Error: directory not found: {dataset_dir}", file=sys.stderr)
        return 1

    images = sorted(p for p in dataset_dir.iterdir() if p.is_file() and p.suffix.lower() in IMAGE_EXTS)
    if not images:
        print(f"Error: no images found in {dataset_dir}", file=sys.stderr)
        return 1

    base_url = args.url.rstrip("/")
    model = args.model
    if not model:
        try:
            model = detect_model(base_url, args.api_key, args.timeout)
        except Exception as e:
            print(f"Error connecting to {base_url}/models: {e}", file=sys.stderr)
            return 1

    prompt = args.prompt or DEFAULT_PROMPT
    if args.trigger:
        prompt += f" Refer to the main subject as '{args.trigger}'."

    print(f"Endpoint: {base_url} | Model: {model} | Format: {args.format} | Images: {len(images)}")

    done = 0
    skipped = 0
    failed = 0
    for idx, img in enumerate(images, 1):
        txt_path = img.with_suffix(".txt")
        if txt_path.is_file() and not args.overwrite:
            skipped += 1
            print(f"[{idx}/{len(images)}] skip (exists): {img.name}")
            continue
        try:
            cap = caption_image(
                base_url=base_url,
                model=model,
                api_key=args.api_key,
                image_path=img,
                prompt=prompt,
                max_tokens=args.max_tokens,
                temperature=args.temperature,
                timeout=args.timeout,
                fmt=args.format,
            )
            txt_path.write_text(cap + "\n", encoding="utf-8")
            done += 1
            print(f"[{idx}/{len(images)}] ok: {img.name} ({len(cap)} chars)")
        except Exception as e:
            failed += 1
            print(f"[{idx}/{len(images)}] FAIL {img.name}: {e}", file=sys.stderr)

    print(f"Finished: {done} captioned, {skipped} skipped, {failed} failed")

    if args.make_metadata and failed == 0:
        maker = Path(__file__).resolve().parent / "make_metadata.py"
        subprocess.run([sys.executable, str(maker), str(dataset_dir), "--strict"], check=True)

    return 0 if failed == 0 else 1


if __name__ == "__main__":
    raise SystemExit(main())
