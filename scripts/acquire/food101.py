"""Acquire Food-101 images from HuggingFace datasets (streaming, no full download).

Entry point: acquire(config, raw_root, target_count, seed) -> int

Idempotent: counts existing files first; skips download if quota already met.
"""

from __future__ import annotations

import argparse
import os
from pathlib import Path

try:
    from datasets import load_dataset  # noqa: F401  (imported for patchability in tests)
except ImportError:
    load_dataset = None  # type: ignore[assignment]


def _count_existing(raw_root: str | Path) -> int:
    """Count JPEG/PNG images already present under raw_root (recursive)."""
    root = Path(raw_root)
    if not root.exists():
        return 0
    count = 0
    for suffix in ("*.jpg", "*.jpeg", "*.png", "*.JPG", "*.JPEG", "*.PNG"):
        count += len(list(root.rglob(suffix)))
    return count


def acquire(config: dict, raw_root: str, target_count: int, seed: int = 20260326) -> int:
    """Download up to target_count Food-101 images from HuggingFace datasets.

    Uses streaming mode so the full dataset is never materialised locally.
    Images are saved as JPEG to: {raw_root}/{class_name}/{i:06d}.jpg

    Args:
        config: The sources.food101 block from data_sources.yaml.
        raw_root: Destination directory for downloaded images.
        target_count: Maximum number of images to download.
        seed: Unused for Food-101 (stream is naturally shuffled on HF side),
              kept for API consistency with other acquire modules.

    Returns:
        Actual number of image files present under raw_root after the call.
    """
    existing = _count_existing(raw_root)
    if existing >= target_count:
        print(f"[food101] Already have {existing} images (target={target_count}). Skipping download.")
        return existing

    dataset_id = config.get("dataset_id", "food101")
    split = config.get("split", "train")

    print(f"[food101] Streaming {dataset_id}/{split} — need {target_count - existing} more images.")

    _ld = load_dataset
    if _ld is None:
        raise ImportError("HuggingFace 'datasets' package is required. Install with: uv sync")

    ds = _ld(dataset_id, split=split, streaming=True, trust_remote_code=False)

    saved = existing
    for item in ds:
        if saved >= target_count:
            break

        # item has 'image' (PIL.Image) and 'label' (int)
        pil_image = item["image"].convert("RGB")
        label: int = item["label"]

        # Resolve class name from dataset features if available
        try:
            class_name = ds.features["label"].int2str(label)  # type: ignore[union-attr]
        except (AttributeError, KeyError):
            class_name = str(label)

        out_dir = Path(raw_root) / class_name
        out_dir.mkdir(parents=True, exist_ok=True)

        # Use a stable filename inside the class dir
        class_files = list(out_dir.glob("*.jpg"))
        idx = len(class_files)
        out_path = out_dir / f"{idx:06d}.jpg"
        if not out_path.exists():
            pil_image.save(out_path, format="JPEG", quality=90)
            saved += 1

    return _count_existing(raw_root)


# ---------------------------------------------------------------------------
# CLI
# ---------------------------------------------------------------------------

def _cli() -> None:
    parser = argparse.ArgumentParser(description="Acquire Food-101 images.")
    parser.add_argument("--config", default="training/data_sources.yaml", help="Path to data_sources.yaml")
    parser.add_argument("--dry-run", action="store_true", help="Print would-download count and exit")
    args = parser.parse_args()

    import yaml  # deferred

    with open(args.config) as fh:
        sources = yaml.safe_load(fh)["sources"]

    cfg = sources["food101"]
    raw_root = cfg["raw_root"]
    target_count = cfg["target_count"]

    existing = _count_existing(raw_root)
    would_download = max(0, target_count - existing)

    if args.dry_run:
        print(f"[food101] dry-run: {existing} already present, would download {would_download} more (target={target_count})")
        return

    result = acquire(cfg, raw_root, target_count)
    print(f"[food101] Done. {result} images under {raw_root}")


if __name__ == "__main__":
    _cli()
