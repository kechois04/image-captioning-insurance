#!/usr/bin/env python3
"""
normalize_images.py — Image Format Unifier
===========================================

Converts all images in data/raw/* to a unified .jpg format.
Also resizes images to a standard size and removes corrupt files.

Supported input formats: .jpg, .jpeg, .png, .jfif, .bmp, .webp, .tiff

Usage:
    python normalize_images.py
"""

from __future__ import annotations

import sys
import shutil
from pathlib import Path
from PIL import Image

if sys.stdout.encoding != "utf-8":
    sys.stdout.reconfigure(encoding="utf-8")

# ─────────────────────────────────────────────────────────────────────────────
BOLD  = "\033[1m";  GREEN = "\033[92m"
CYAN  = "\033[96m"; YELLOW = "\033[93m"
RED   = "\033[91m"; RESET = "\033[0m"

BASE_DIR    = Path(__file__).resolve().parent
RAW_DIR     = BASE_DIR / "data" / "raw"
TARGET_EXT  = ".jpg"
TARGET_SIZE = (224, 224)   # standard size for ML models
QUALITY     = 95           # JPEG quality

SUPPORTED = {".jpg", ".jpeg", ".png", ".jfif", ".bmp", ".webp", ".tiff"}

# ─────────────────────────────────────────────────────────────────────────────

def normalize_folder(folder: Path) -> dict:
    """Convert all images in a folder to uniform JPG 224x224."""
    stats = {"converted": 0, "skipped": 0, "corrupt": 0, "already_ok": 0}

    files = [f for f in sorted(folder.iterdir())
             if f.is_file() and f.suffix.lower() in SUPPORTED]

    for i, img_path in enumerate(files, 1):
        ext = img_path.suffix.lower()

        # Already a .jpg with the right name → just resize if needed
        if ext == TARGET_EXT:
            try:
                img = Image.open(img_path).convert("RGB")
                if img.size != TARGET_SIZE:
                    img = img.resize(TARGET_SIZE, Image.LANCZOS)
                    img.save(img_path, "JPEG", quality=QUALITY)
                    stats["converted"] += 1
                else:
                    stats["already_ok"] += 1
                continue
            except Exception:
                img_path.unlink(missing_ok=True)
                stats["corrupt"] += 1
                continue

        # Other format → convert to .jpg
        new_path = img_path.with_suffix(TARGET_EXT)
        try:
            img = Image.open(img_path).convert("RGB")
            img = img.resize(TARGET_SIZE, Image.LANCZOS)
            img.save(new_path, "JPEG", quality=QUALITY)
            img_path.unlink()   # remove original
            stats["converted"] += 1
        except Exception as e:
            print(f"    {RED}✘  Corrupt file removed: {img_path.name}{RESET}")
            img_path.unlink(missing_ok=True)
            stats["corrupt"] += 1

    return stats


def main() -> None:
    print(f"\n{CYAN}{BOLD}{'═'*55}{RESET}")
    print(f"{CYAN}{BOLD}  Image Normalizer — → unified JPG {TARGET_SIZE[0]}×{TARGET_SIZE[1]}{RESET}")
    print(f"{CYAN}{BOLD}{'═'*55}{RESET}\n")

    if not RAW_DIR.exists():
        print(f"{RED}Directory not found: {RAW_DIR}{RESET}")
        return

    folders = [f for f in sorted(RAW_DIR.iterdir()) if f.is_dir()]
    if not folders:
        print(f"{YELLOW}No subfolders found in {RAW_DIR}{RESET}")
        return

    total_converted = 0
    total_corrupt   = 0

    print(f"  {'Folder':<15} {'Before':>7} {'Converted':>10} {'Corrupt':>8} {'After':>7}")
    print(f"  {'─'*15} {'─'*7} {'─'*10} {'─'*8} {'─'*7}")

    for folder in folders:
        before = sum(1 for f in folder.iterdir()
                     if f.is_file() and f.suffix.lower() in SUPPORTED)

        stats = normalize_folder(folder)

        after = sum(1 for f in folder.iterdir()
                    if f.is_file() and f.suffix.lower() == TARGET_EXT)

        total_converted += stats["converted"]
        total_corrupt   += stats["corrupt"]

        corrupt_str = f"{RED}{stats['corrupt']}{RESET}" if stats["corrupt"] else "0"
        print(f"  {folder.name:<15} {before:>7} {stats['converted']:>10} "
              f"{corrupt_str:>8} {after:>7}")

    print(f"\n  {GREEN}{BOLD}Done!{RESET}")
    print(f"  Converted : {total_converted} files → .jpg {TARGET_SIZE[0]}×{TARGET_SIZE[1]}")
    if total_corrupt:
        print(f"  {YELLOW}Removed   : {total_corrupt} corrupt files{RESET}")

    # Final summary
    print(f"\n  {'─'*35}")
    print(f"  {'Folder':<15} {'Images':>8}")
    print(f"  {'─'*15} {'─'*8}")
    total = 0
    for folder in folders:
        n = sum(1 for f in folder.iterdir()
                if f.is_file() and f.suffix.lower() == TARGET_EXT)
        bar = "█" * (n // 5)
        print(f"  {folder.name:<15} {n:>5}  {bar}")
        total += n
    print(f"  {'─'*35}")
    print(f"  {'TOTAL':<15} {total:>5}")
    print(f"\n  → Now run:  {BOLD}python benchmark.py{RESET}\n")


if __name__ == "__main__":
    main()
