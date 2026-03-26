"""Generate food_boundary_guard train/val manifests from raw image directories.

Scans food101 and coco_nonfood raw directories and writes two CSVs:
  training/manifests/food_boundary_guard_train.csv
  training/manifests/food_boundary_guard_val.csv

Run this after datasets finish downloading. Does not trigger any downloads.
"""

from __future__ import annotations

import argparse
import csv
import random
import sys
from pathlib import Path

FIELDNAMES = [
    "image_path",
    "label",
    "split",
    "source",
    "synthetic",
    "group_id",
    "notes",
]


def _collect_food101_rows(food101_root: Path) -> list[dict]:
    """Scan food101 train/ and validation/ subdirs, one row per image."""
    rows = []
    # food101 layout: {split}/{class_name}/*.jpg
    # "train" and "validation" are the two split dirs on disk
    split_map = {"train": "train", "validation": "val"}
    for disk_split, manifest_split in split_map.items():
        split_dir = food101_root / disk_split
        if not split_dir.exists():
            print(
                f"[generate_manifests] WARNING: food101 {disk_split} dir not found: {split_dir}",
                file=sys.stderr,
            )
            continue
        for class_dir in sorted(split_dir.iterdir()):
            if not class_dir.is_dir():
                continue
            class_name = class_dir.name
            group_id = f"food-{manifest_split}-{class_name}"
            for img_path in sorted(class_dir.glob("*.jpg")):
                rows.append(
                    {
                        "image_path": str(img_path),
                        "label": 1,
                        "split": manifest_split,
                        "source": "Food-101",
                        "synthetic": "false",
                        "group_id": group_id,
                        "notes": f"Food-101 {class_name}",
                    }
                )
    return rows


def _collect_coco_rows(coco_root: Path, seed: int) -> list[dict]:
    """Scan flat coco_nonfood dir, shuffle deterministically, split 80/20."""
    if not coco_root.exists():
        print(
            f"[generate_manifests] WARNING: coco_nonfood dir not found: {coco_root}",
            file=sys.stderr,
        )
        return []

    images = sorted(coco_root.glob("*.jpg"))
    if not images:
        print(
            f"[generate_manifests] WARNING: no .jpg images found in {coco_root}",
            file=sys.stderr,
        )
        return []

    rng = random.Random(seed)
    images = list(images)
    rng.shuffle(images)

    split_idx = int(len(images) * 0.8)
    train_imgs = images[:split_idx]
    val_imgs = images[split_idx:]

    rows = []
    for split, img_list in (("train", train_imgs), ("val", val_imgs)):
        group_id = f"nonfood-{split}"
        for img_path in img_list:
            rows.append(
                {
                    "image_path": str(img_path),
                    "label": 0,
                    "split": split,
                    "source": "COCO",
                    "synthetic": "false",
                    "group_id": group_id,
                    "notes": "COCO non-food",
                }
            )
    return rows


def _write_manifests(rows: list[dict], output_dir: Path) -> tuple[Path, Path]:
    """Split rows by split field and write two CSVs. Returns (train_path, val_path)."""
    output_dir.mkdir(parents=True, exist_ok=True)
    train_path = output_dir / "food_boundary_guard_train.csv"
    val_path = output_dir / "food_boundary_guard_val.csv"

    train_rows = [r for r in rows if r["split"] == "train"]
    val_rows = [r for r in rows if r["split"] == "val"]

    for path, split_rows in ((train_path, train_rows), (val_path, val_rows)):
        with path.open("w", newline="", encoding="utf-8") as fh:
            writer = csv.DictWriter(fh, fieldnames=FIELDNAMES)
            writer.writeheader()
            writer.writerows(split_rows)

    return train_path, val_path


def _print_stats(rows: list[dict], train_path: Path, val_path: Path) -> None:
    from collections import Counter

    by_source_split = Counter((r["source"], r["split"]) for r in rows)
    total = len(rows)
    print(f"\n[generate_manifests] Summary: {total} total rows")
    for (source, split), count in sorted(by_source_split.items()):
        print(f"  {source:<12} {split:<6}  {count:>7} rows")
    print(f"\n  Wrote: {train_path}")
    print(f"  Wrote: {val_path}")


def main() -> int:
    parser = argparse.ArgumentParser(
        description="Generate food_boundary_guard train/val manifests from raw image directories."
    )
    parser.add_argument(
        "--food101-root",
        default="data/raw/food101",
        help="Path to food101 raw root (default: data/raw/food101)",
    )
    parser.add_argument(
        "--coco-root",
        default="data/raw/coco_nonfood",
        help="Path to coco_nonfood raw root (default: data/raw/coco_nonfood)",
    )
    parser.add_argument(
        "--seed",
        type=int,
        default=42,
        help="Random seed for coco_nonfood train/val split (default: 42)",
    )
    parser.add_argument(
        "--output-dir",
        default="training/manifests",
        help="Output directory for manifest CSVs (default: training/manifests)",
    )
    args = parser.parse_args()

    food101_root = Path(args.food101_root)
    coco_root = Path(args.coco_root)
    output_dir = Path(args.output_dir)

    print(f"[generate_manifests] Scanning food101 at: {food101_root}")
    food_rows = _collect_food101_rows(food101_root)
    print(f"[generate_manifests] Found {len(food_rows)} food101 rows")

    print(f"[generate_manifests] Scanning coco_nonfood at: {coco_root}")
    coco_rows = _collect_coco_rows(coco_root, seed=args.seed)
    print(f"[generate_manifests] Found {len(coco_rows)} coco_nonfood rows")

    all_rows = food_rows + coco_rows
    if not all_rows:
        print(
            "[generate_manifests] ERROR: zero rows collected — no images found in either directory.",
            file=sys.stderr,
        )
        return 1

    train_path, val_path = _write_manifests(all_rows, output_dir)

    # Validate both manifests using the datasets module
    try:
        from training.datasets import validate_manifest

        validate_manifest(train_path)
        validate_manifest(val_path)
        print("[generate_manifests] Both manifests passed validate_manifest() ✓")
    except Exception as exc:
        print(
            f"[generate_manifests] ERROR: manifest validation failed: {exc}",
            file=sys.stderr,
        )
        return 1

    _print_stats(all_rows, train_path, val_path)
    return 0


if __name__ == "__main__":
    sys.exit(main())
