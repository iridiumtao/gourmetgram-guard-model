"""Manifest-driven dataset loading and validation helpers."""

from __future__ import annotations

import csv
import json
from collections import Counter
from pathlib import Path
from typing import Any, Iterable

from PIL import Image
from torch.utils.data import Dataset

REQUIRED_FIELDS = [
    "image_path",
    "label",
    "split",
    "source",
    "synthetic",
    "group_id",
    "notes",
]

HARMFUL_CONTENT_OPTIONAL_FIELDS = [
    "composite_background_path",
    "composite_food_path",
    "composite_extra_path",
]


def _normalize_row(row: dict[str, Any]) -> dict[str, Any]:
    normalized = dict(row)
    normalized["label"] = int(row["label"])
    normalized["synthetic"] = str(row["synthetic"]).strip().lower() in {"1", "true", "yes"}
    return normalized


def load_manifest(manifest_path: str | Path) -> list[dict[str, Any]]:
    path = Path(manifest_path)
    suffix = path.suffix.lower()
    if suffix == ".csv":
        with path.open(newline="", encoding="utf-8") as handle:
            return [_normalize_row(row) for row in csv.DictReader(handle)]
    if suffix == ".jsonl":
        rows = []
        with path.open(encoding="utf-8") as handle:
            for line in handle:
                if line.strip():
                    rows.append(_normalize_row(json.loads(line)))
        return rows
    raise ValueError(f"Unsupported manifest format: {path}")


def validate_manifest(
    manifest_path: str | Path,
    *,
    require_harmful_content_fields: bool | None = None,
) -> list[dict[str, Any]]:
    rows = load_manifest(manifest_path)
    if not rows:
        raise ValueError(f"Manifest is empty: {manifest_path}")

    header_fields = set(rows[0])
    missing = [field for field in REQUIRED_FIELDS if field not in header_fields]
    if missing:
        raise ValueError(f"Manifest {manifest_path} is missing required fields: {missing}")

    if require_harmful_content_fields is None:
        require_harmful_content_fields = any(field in header_fields for field in HARMFUL_CONTENT_OPTIONAL_FIELDS)
    if require_harmful_content_fields:
        missing_harmful_content = [field for field in HARMFUL_CONTENT_OPTIONAL_FIELDS if field not in header_fields]
        if missing_harmful_content:
            raise ValueError(
                f"Manifest {manifest_path} is missing harmful-content fields: {missing_harmful_content}"
            )

    synthetic_groups: dict[str, set[str]] = {}
    for row in rows:
        if row["split"] not in {"train", "val"}:
            raise ValueError(f"Unsupported split '{row['split']}' in {manifest_path}")
        if row["label"] not in {0, 1}:
            raise ValueError(f"Label must be 0 or 1 in {manifest_path}: {row['label']}")
        if row["synthetic"]:
            synthetic_groups.setdefault(row["split"], set()).add(str(row["group_id"]))

    if require_harmful_content_fields:
        train_groups = synthetic_groups.get("train", set())
        val_groups = synthetic_groups.get("val", set())
        overlap = train_groups & val_groups
        if overlap:
            raise ValueError(f"Synthetic group_id leakage detected in {manifest_path}: {sorted(overlap)}")
        train_positive = sum(1 for row in rows if row["split"] == "train" and row["label"] == 1)
        train_synth = sum(
            1 for row in rows if row["split"] == "train" and row["label"] == 1 and row["synthetic"]
        )
        if train_positive:
            ratio = train_synth / train_positive
            if not 0.15 <= ratio <= 0.25:
                raise ValueError(f"Synthetic harmful ratio must stay in the 15-25% band, got {ratio:.3f}")

    return rows


def summarize_split(rows: Iterable[dict[str, Any]]) -> dict[str, Any]:
    rows_list = list(rows)
    by_split = Counter(row["split"] for row in rows_list)
    by_label = Counter(row["label"] for row in rows_list)
    by_source = Counter(row["source"] for row in rows_list)
    synthetic = sum(1 for row in rows_list if row["synthetic"])
    return {
        "rows": len(rows_list),
        "by_split": dict(by_split),
        "by_label": dict(by_label),
        "by_source": dict(by_source),
        "synthetic_rows": synthetic,
    }


class ManifestImageDataset(Dataset):
    """Load images and labels from a checked-in manifest instead of folder names."""

    def __init__(self, manifest_path: str | Path, transform=None) -> None:
        self.manifest_path = Path(manifest_path)
        self.rows = validate_manifest(self.manifest_path)
        self.transform = transform

    def __len__(self) -> int:
        return len(self.rows)

    def __getitem__(self, index: int):
        row = self.rows[index]
        image = Image.open(row["image_path"]).convert("RGB")
        if self.transform is not None:
            image = self.transform(image)
        return image, row["label"], row
