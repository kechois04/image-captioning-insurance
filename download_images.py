#!/usr/bin/env python3
"""
download_images.py — Dataset Image Downloader
==============================================

Downloads images for each paint type from Google Images (with Bing as fallback).
Images are saved in:
    data/raw/GLYCERO/
    data/raw/VINYLIQUE/
    data/raw/STUCCO/
    data/raw/KHAYAL/

Usage:
    python download_images.py                      # Download all 4 types
    python download_images.py --type KHAYAL        # Download one specific type
    python download_images.py --max 50             # Download 50 images per type
    python download_images.py --engine bing        # Use Bing instead of Google

Author : ImageCap Internship
"""

from __future__ import annotations

import sys
import os
import time
import shutil
import argparse
import logging
from pathlib import Path

if sys.stdout.encoding != "utf-8":
    sys.stdout.reconfigure(encoding="utf-8")

# ─────────────────────────────────────────────────────────────────────────────
# Configuration
# ─────────────────────────────────────────────────────────────────────────────
BASE_DIR   = Path(__file__).resolve().parent
OUTPUT_DIR = BASE_DIR / "data" / "raw"

BOLD   = "\033[1m"
GREEN  = "\033[92m"
CYAN   = "\033[96m"
YELLOW = "\033[93m"
RED    = "\033[91m"
RESET  = "\033[0m"

# Paint types → search keywords (multiple queries per type for diversity)
PAINT_QUERIES = {
    "GLYCERO": [
        "peinture glycérophtalique mur maroc",
        "peinture glycero appliquee surface",
        "alkyd paint wall texture close up",
        "glycero peinture bâtiment façade",
    ],
    "VINYLIQUE": [
        "peinture vinylique mur intérieur maroc",
        "peinture acrylique murale blanche",
        "vinyl emulsion paint wall texture",
        "peinture latex mat mur maroc",
    ],
    "STUCCO": [
        "stucco décoratif mur marocain",
        "enduit stucco texturé intérieur",
        "stucco wall texture Morocco",
        "crépi stucco façade decoration maroc",
    ],
    "KHAYAL": [
        "peinture khayal maroc",
        "khayal décoratif mur maroc",
        "peinture effet khayal decoration",
        "enduit décoratif marocain velours",
    ],
}

# ─────────────────────────────────────────────────────────────────────────────
# Helpers
# ─────────────────────────────────────────────────────────────────────────────

def setup_logging() -> None:
    """Silence icrawler's verbose logging."""
    logging.basicConfig(level=logging.WARNING)
    for logger_name in ["icrawler", "urllib3", "PIL"]:
        logging.getLogger(logger_name).setLevel(logging.ERROR)


def count_images(folder: Path) -> int:
    """Count image files in a folder."""
    exts = {".jpg", ".jpeg", ".png", ".webp", ".bmp"}
    return sum(1 for f in folder.iterdir() if f.suffix.lower() in exts)


def rename_sequentially(folder: Path, prefix: str, start: int = 1) -> int:
    """
    Rename all images in folder to prefix_001.jpg, prefix_002.jpg, etc.
    Returns the next available index.
    """
    exts = {".jpg", ".jpeg", ".png", ".webp", ".bmp"}
    images = sorted(f for f in folder.iterdir() if f.suffix.lower() in exts)
    idx = start
    for img in images:
        new_name = folder / f"{prefix}_{idx:04d}.jpg"
        if img != new_name:
            try:
                img.rename(new_name)
            except Exception:
                pass
        idx += 1
    return idx


# ─────────────────────────────────────────────────────────────────────────────
# Downloaders
# ─────────────────────────────────────────────────────────────────────────────

def download_with_google(query: str, save_dir: Path, max_num: int) -> int:
    """
    Download images using icrawler's GoogleImageCrawler.
    Returns the number of images downloaded.
    """
    from icrawler.builtin import GoogleImageCrawler

    before = count_images(save_dir)
    crawler = GoogleImageCrawler(
        storage={"root_dir": str(save_dir)},
        log_level=logging.ERROR,
    )
    try:
        crawler.crawl(
            keyword=query,
            max_num=max_num,
            file_idx_offset="auto",
            filters={"size": "medium"},
        )
    except Exception as e:
        print(f"    {YELLOW}⚠  Google error: {e}{RESET}")

    after = count_images(save_dir)
    return after - before


def download_with_bing(query: str, save_dir: Path, max_num: int) -> int:
    """
    Download images using icrawler's BingImageCrawler (more reliable fallback).
    Returns the number of images downloaded.
    """
    from icrawler.builtin import BingImageCrawler

    before = count_images(save_dir)
    crawler = BingImageCrawler(
        storage={"root_dir": str(save_dir)},
        log_level=logging.ERROR,
    )
    try:
        crawler.crawl(
            keyword=query,
            max_num=max_num,
            file_idx_offset="auto",
            filters={"size": "medium"},
        )
    except Exception as e:
        print(f"    {YELLOW}⚠  Bing error: {e}{RESET}")

    after = count_images(save_dir)
    return after - before


# ─────────────────────────────────────────────────────────────────────────────
# Main download logic
# ─────────────────────────────────────────────────────────────────────────────

def download_paint_type(
    paint_type: str,
    queries: list[str],
    max_total: int,
    engine: str,
) -> None:
    """
    Download images for one paint type using multiple search queries.

    Args:
        paint_type : folder name (e.g. "KHAYAL")
        queries    : list of search strings
        max_total  : total images to collect for this type
        engine     : "google" or "bing"
    """
    save_dir = OUTPUT_DIR / paint_type
    save_dir.mkdir(parents=True, exist_ok=True)

    already = count_images(save_dir)
    needed  = max(0, max_total - already)

    print(f"\n  {BOLD}{paint_type}{RESET}")
    print(f"  Already on disk: {already}  |  Target: {max_total}  |  To download: {needed}")

    if needed == 0:
        print(f"  {GREEN}✔  Already have enough images!{RESET}")
        return

    # Distribute downloads across queries
    per_query = max(1, needed // len(queries)) + 5  # +5 for losses/duplicates
    total_downloaded = 0

    for i, query in enumerate(queries, 1):
        remaining = needed - total_downloaded
        if remaining <= 0:
            break

        n = min(per_query, remaining + 5)
        print(f"  [{i}/{len(queries)}] Searching: \"{query}\" ({n} images) …", end=" ", flush=True)

        if engine == "bing":
            got = download_with_bing(query, save_dir, n)
        else:
            got = download_with_google(query, save_dir, n)
            # Fallback to Bing if Google returned nothing
            if got == 0:
                print(f"{YELLOW}Google returned 0, trying Bing …{RESET}", end=" ", flush=True)
                got = download_with_bing(query, save_dir, n)

        total_downloaded += got
        print(f"{GREEN}+{got}{RESET}")
        time.sleep(1)  # polite delay between queries

    final_count = count_images(save_dir)
    print(f"  {GREEN}✔  {paint_type}: {final_count} images total on disk{RESET}")


# ─────────────────────────────────────────────────────────────────────────────
# Entry point
# ─────────────────────────────────────────────────────────────────────────────

def main() -> None:
    parser = argparse.ArgumentParser(
        description="Download paint type images for the classification dataset."
    )
    parser.add_argument(
        "--type",
        choices=list(PAINT_QUERIES.keys()),
        default=None,
        help="Download only one specific paint type (default: all 4)",
    )
    parser.add_argument(
        "--max",
        type=int,
        default=100,
        help="Target number of images per type (default: 100)",
    )
    parser.add_argument(
        "--engine",
        choices=["google", "bing"],
        default="bing",
        help="Search engine to use (default: bing — more reliable)",
    )
    args = parser.parse_args()

    setup_logging()

    print(f"\n{CYAN}{BOLD}{'═'*60}{RESET}")
    print(f"{CYAN}{BOLD}  Paint Image Downloader{RESET}")
    print(f"{CYAN}{BOLD}  Engine: {args.engine.upper()}  |  Target: {args.max} images/type{RESET}")
    print(f"{CYAN}{BOLD}{'═'*60}{RESET}")
    print(f"\n  Output directory: {OUTPUT_DIR}\n")

    types_to_download = (
        {args.type: PAINT_QUERIES[args.type]}
        if args.type
        else PAINT_QUERIES
    )

    for paint_type, queries in types_to_download.items():
        download_paint_type(
            paint_type=paint_type,
            queries=queries,
            max_total=args.max,
            engine=args.engine,
        )
        time.sleep(2)  # pause between types

    # Summary
    print(f"\n{BOLD}{'─'*40}{RESET}")
    print(f"{BOLD}  Final dataset summary:{RESET}")
    total = 0
    for paint_type in PAINT_QUERIES:
        folder = OUTPUT_DIR / paint_type
        n = count_images(folder) if folder.exists() else 0
        bar = "█" * (n // 5) + "░" * ((100 - n) // 5)
        print(f"  {paint_type:<12} {n:>4} imgs  [{bar}] {'✔' if n >= args.max else '...'}")
        total += n
    print(f"\n  {GREEN}{BOLD}Total: {total} images{RESET}")
    print(f"\n  Next step: run  {BOLD}python benchmark.py{RESET}  to re-run the benchmark!\n")


if __name__ == "__main__":
    main()
