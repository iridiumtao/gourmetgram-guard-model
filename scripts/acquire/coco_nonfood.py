"""Acquire non-food COCO 2017 images via pycocotools annotation index + HTTP fetch.

Entry point: acquire(config, raw_root, target_count, seed) -> int

Idempotent: skips already-downloaded image IDs.
Excludes food-adjacent COCO categories listed in config['exclude_cat_names'].
"""

from __future__ import annotations

import argparse
import io
import os
import random
import tempfile
import zipfile
from pathlib import Path
from typing import Optional

try:
    import requests  # noqa: F401  (module-level import for test patchability)
except ImportError:
    requests = None  # type: ignore[assignment]

try:
    from pycocotools.coco import COCO  # noqa: F401  (module-level import for test patchability)
except ImportError:
    COCO = None  # type: ignore[assignment]


def _count_existing(raw_root: str | Path) -> int:
    root = Path(raw_root)
    if not root.exists():
        return 0
    count = 0
    for suffix in ("*.jpg", "*.jpeg", "*.png"):
        count += len(list(root.rglob(suffix)))
    return count


def _get_or_download_annotations(raw_root: str | Path, annotations_url: str, annotations_subpath: str) -> str:
    """Download COCO annotations zip (cached) and return path to extracted JSON."""
    cache_dir = Path(raw_root).parent / ".cache"
    cache_dir.mkdir(parents=True, exist_ok=True)
    zip_path = cache_dir / "coco_annotations.zip"
    extracted_dir = cache_dir / "coco_annotations"
    json_path = extracted_dir / Path(annotations_subpath).name

    if json_path.exists():
        return str(json_path)

    import requests

    print(f"[coco_nonfood] Downloading annotations from {annotations_url} ...")
    response = requests.get(annotations_url, stream=True, timeout=300)
    response.raise_for_status()
    with open(zip_path, "wb") as fh:
        for chunk in response.iter_content(chunk_size=1 << 20):
            fh.write(chunk)

    print("[coco_nonfood] Extracting annotations ...")
    extracted_dir.mkdir(parents=True, exist_ok=True)
    with zipfile.ZipFile(zip_path) as zf:
        # Only extract the specific annotation file we need
        annotation_member = annotations_subpath
        zf.extract(annotation_member, path=str(cache_dir / "coco_annotations_root"))

    # Move to expected location
    extracted_source = cache_dir / "coco_annotations_root" / annotations_subpath
    extracted_dir.mkdir(parents=True, exist_ok=True)
    import shutil
    shutil.move(str(extracted_source), str(json_path))

    return str(json_path)


def acquire(config: dict, raw_root: str, target_count: int, seed: int = 20260326) -> int:
    """Download target_count non-food COCO images, excluding food-adjacent categories.

    Args:
        config: The sources.coco_nonfood block from data_sources.yaml.
        raw_root: Destination directory for downloaded images.
        target_count: Maximum number of images to download.
        seed: Random seed for reproducible image selection.

    Returns:
        Actual number of image files present under raw_root after the call.
    """
    existing = _count_existing(raw_root)
    if existing >= target_count:
        print(f"[coco_nonfood] Already have {existing} images (target={target_count}). Skipping download.")
        return existing

    annotations_url = config["annotations_url"]
    annotations_subpath = config["annotations_subpath"]
    exclude_cat_names: list[str] = config.get("exclude_cat_names", [])

    json_path = _get_or_download_annotations(raw_root, annotations_url, annotations_subpath)
    print(f"[coco_nonfood] Loading COCO annotations from {json_path} ...")
    coco = COCO(json_path)

    # Collect all category IDs to exclude
    all_cats = coco.loadCats(coco.getCatIds())
    exclude_set = {name.lower() for name in exclude_cat_names}
    exclude_cat_ids = [cat["id"] for cat in all_cats if cat["name"].lower() in exclude_set]

    # Get all image IDs, then remove ones that contain excluded categories
    all_img_ids = set(coco.getImgIds())
    excluded_img_ids = set()
    for cat_id in exclude_cat_ids:
        excluded_img_ids.update(coco.getImgIds(catIds=[cat_id]))
    
    img_ids = list(all_img_ids - excluded_img_ids)
    random.seed(seed)
    random.shuffle(img_ids)

    # Only need target_count - existing more
    need = target_count - existing
    selected_ids = img_ids[:need + 100]  # small overshoot for skips

    out_dir = Path(raw_root)
    out_dir.mkdir(parents=True, exist_ok=True)

    saved = existing
    for img_id in selected_ids:
        if saved >= target_count:
            break

        # Skip if already downloaded
        out_path = out_dir / f"{img_id}.jpg"
        if out_path.exists():
            saved += 1
            continue

        img_info = coco.loadImgs(img_id)[0]
        url = img_info.get("coco_url") or img_info.get("flickr_url")
        if not url:
            continue

        try:
            response = requests.get(url, timeout=30)
            response.raise_for_status()
            with open(out_path, "wb") as fh:
                fh.write(response.content)
            saved += 1
        except Exception as exc:
            print(f"[coco_nonfood] Failed to download image {img_id}: {exc}")

    return _count_existing(raw_root)


if __name__ == "__main__":
    import yaml

    parser = argparse.ArgumentParser(description="Acquire non-food COCO images.")
    parser.add_argument("--config", default="training/data_sources.yaml")
    parser.add_argument("--dry-run", action="store_true")
    args = parser.parse_args()

    with open(args.config) as fh:
        sources = yaml.safe_load(fh)["sources"]

    cfg = sources["coco_nonfood"]
    existing = _count_existing(cfg["raw_root"])
    if args.dry_run:
        print(f"[coco_nonfood] dry-run: {existing} present, would download {max(0, cfg['target_count'] - existing)} more")
    else:
        result = acquire(cfg, cfg["raw_root"], cfg["target_count"], cfg.get("seed", 20260326))
        print(f"[coco_nonfood] Done. {result} images.")
