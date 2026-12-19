#!/usr/bin/env python3
"""Generate Hugging Face imagefolder metadata.jsonl from sidecar .txt caption files.

Usage:
  ./make_metadata.py /path/to/dataset
  ./make_metadata.py /path/to/dataset --default-caption "a photo of sks_subject"
  ./make_metadata.py /path/to/dataset --prefix "sks_subject, "
"""

from __future__ import annotations

import argparse
import json
import sys
from pathlib import Path

IMAGE_EXTS = {".png", ".jpg", ".jpeg", ".webp", ".bmp"}


def main() -> int:
    parser = argparse.ArgumentParser(
        description="Convert image + .txt sidecar captions into metadata.jsonl for diffusers imagefolder."
    )
    parser.add_argument("dataset_dir", type=Path, help="Directory containing images and .txt caption files")
    parser.add_argument(
        "--default-caption",
        default="",
        help="Fallback caption if an image has no matching .txt file (default: empty string)",
    )
    parser.add_argument(
        "--prefix",
        default="",
        help="Optional text prepended to every caption (e.g. a trigger word)",
    )
    parser.add_argument(
        "--strict",
        action="store_true",
        help="Fail with non-zero exit if any image is missing a matching .txt file",
    )
    parser.add_argument(
        "--keep-txt",
        action="store_true",
        help="Keep .txt files in place (note: HF datasets may misdetect folders containing .txt files as text-only)",
    )
    args = parser.parse_args()

    dataset_dir: Path = args.dataset_dir.expanduser().resolve()
    if not dataset_dir.is_dir():
        print(f"Error: directory not found: {dataset_dir}", file=sys.stderr)
        return 1

    images = sorted(
        p for p in dataset_dir.iterdir() if p.is_file() and p.suffix.lower() in IMAGE_EXTS
    )
    if not images:
        print(f"Error: no images ({', '.join(sorted(IMAGE_EXTS))}) found in {dataset_dir}", file=sys.stderr)
        return 1

    rows = []
    missing = []
    for img in images:
        txt_path = img.with_suffix(".txt")
        if txt_path.is_file():
            caption = txt_path.read_text(encoding="utf-8").strip()
        else:
            missing.append(img.name)
            caption = args.default_caption

        if args.prefix:
            caption = f"{args.prefix}{caption}"

        rows.append({"file_name": img.name, "text": caption})

    if missing and args.strict:
        print(f"Error: {len(missing)} image(s) missing .txt files: {', '.join(missing[:10])}", file=sys.stderr)
        return 1

    out_path = dataset_dir / "metadata.jsonl"
    with out_path.open("w", encoding="utf-8") as f:
        for row in rows:
            f.write(json.dumps(row, ensure_ascii=False) + "\n")

    moved = 0
    if not args.keep_txt:
        txt_files = [p for p in dataset_dir.iterdir() if p.is_file() and p.suffix.lower() == ".txt"]
        if txt_files:
            backup_dir = dataset_dir / ".txt_backup"
            backup_dir.mkdir(exist_ok=True)
            for txt in txt_files:
                txt.rename(backup_dir / txt.name)
                moved += 1

    msg = f"Wrote {out_path} ({len(rows)} images, {len(rows) - len(missing)} with .txt, {len(missing)} missing .txt)"
    if moved:
        msg += f" — moved {moved} .txt file(s) to .txt_backup/ so HF datasets loads as imagefolder"
    print(msg)
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
