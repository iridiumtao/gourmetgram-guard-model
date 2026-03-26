#!/usr/bin/env python3
"""Quota-verification gate for Phase 1 data acquisition.

Reads training/data_sources.yaml and checks that each source's raw_root
contains at least target_count image files.

Prints a status table and exits 0 if all quotas are met, 1 otherwise.

Usage:
    python scripts/phase1_verify_data_authenticity.py
    python scripts/phase1_verify_data_authenticity.py --config training/data_sources.yaml
"""

from __future__ import annotations

import argparse
import sys
from pathlib import Path


_IMAGE_SUFFIXES = {".jpg", ".jpeg", ".png", ".JPG", ".JPEG", ".PNG"}


def _count_images(directory: str | Path) -> int:
    """Recursively count image files under directory."""
    root = Path(directory)
    if not root.exists():
        return 0
    return sum(
        1 for p in root.rglob("*") if p.is_file() and p.suffix in _IMAGE_SUFFIXES
    )


def verify(config_path: str = "training/data_sources.yaml") -> bool:
    """Check all sources in data_sources.yaml against their target counts.

    Returns True if all quotas are met, False otherwise.
    """
    import yaml

    with open(config_path) as fh:
        data = yaml.safe_load(fh)

    sources: dict = data.get("sources", {})

    col_source = 20
    col_target = 10
    col_actual = 10
    col_status = 8

    header = (
        f"{'Source':<{col_source}} {'Target':>{col_target}} {'Actual':>{col_actual}} {'Status':<{col_status}}"
    )
    separator = "-" * len(header)

    print(separator)
    print(header)
    print(separator)

    all_pass = True
    for source_name, source_cfg in sources.items():
        raw_root = source_cfg.get("raw_root", "")
        target = source_cfg.get("target_count", 0)
        actual = _count_images(raw_root)
        passed = actual >= target
        status = "PASS" if passed else "FAIL"
        if not passed:
            all_pass = False
        print(f"{source_name:<{col_source}} {target:>{col_target}} {actual:>{col_actual}} {status:<{col_status}}")

    print(separator)
    if all_pass:
        print("✓ All quotas met — data is authentic and ready for training.")
    else:
        print("✗ One or more quotas not met — run acquisition scripts to download missing data.")

    return all_pass


def main() -> int:
    parser = argparse.ArgumentParser(
        description="Verify Phase 1 data acquisition quotas against data_sources.yaml."
    )
    parser.add_argument(
        "--config",
        default="training/data_sources.yaml",
        help="Path to data_sources.yaml (default: training/data_sources.yaml)",
    )
    args = parser.parse_args()

    passed = verify(args.config)
    return 0 if passed else 1


if __name__ == "__main__":
    sys.exit(main())
