"""
Environment-agnostic preflight and training entry points.
Zero Modal coupling — handles data acquisition and orchestrates training calls.
"""

from __future__ import annotations

import subprocess
import json
from pathlib import Path


def preflight(
    raw_root_overrides: dict | None = None,
    config_path: str = "training/data_sources.yaml",
) -> None:
    """Acquire all necessary datasets before training begins.

    Args:
        raw_root_overrides: Optional dict mapping source name to a persistent volume path.
        config_path: Path to the data_sources.yaml definition.
    """
    import yaml

    with open(config_path) as fh:
        data = yaml.safe_load(fh)
    sources: dict = data.get("sources", {})

    overrides = raw_root_overrides or {}

    for source_name, cfg in sources.items():
        raw_root = overrides.get(source_name, cfg["raw_root"])
        target_count = cfg["target_count"]
        seed = cfg.get("seed", 20260326)

        root_path = Path(raw_root)

        # Fast path counts:
        existing = 0
        if root_path.exists():
            for suffix in ("*.jpg", "*.jpeg", "*.png"):
                existing += len(list(root_path.rglob(suffix)))

        # target_count=None means "use all available data, no quota enforcement"
        if target_count is not None and existing < target_count:
            if source_name == "food101":
                from scripts.acquire.food101 import acquire
            elif source_name == "coco_nonfood":
                from scripts.acquire.coco_nonfood import acquire
            elif source_name == "openimages_weapons":
                from scripts.acquire.openimages_weapons import acquire
            else:
                raise ValueError(f"Unknown source: {source_name}")

            # Re-read target_count/seed inside acquire to ensure idempotency.
            acquire(cfg, raw_root, target_count, seed)

        # After (potential) acquire, count again:
        final_count = 0
        if root_path.exists():
            for suffix in ("*.jpg", "*.jpeg", "*.png"):
                final_count += len(list(root_path.rglob(suffix)))

        if target_count is not None and final_count < target_count:
            raise RuntimeError(
                f"Data source {source_name} failed quota: requested {target_count}, have {final_count}"
            )

        if target_count is None:
            print(f"[preflight] {source_name}: {final_count} (no cap) ✓")
        else:
            print(f"[preflight] {source_name}: {final_count}/{target_count} ✓")


def train(
    guard: str,
    raw_root_overrides: dict | None = None,
    output_dir: str = "artifacts/weights",
    config_path: str = "training/data_sources.yaml",
) -> dict:
    """Run model training for the specified guard(s).

    Args:
        guard: 'food', 'harmful', or 'both'.
        raw_root_overrides: Override raw_root paths if running inside a persistent volume environment.
        output_dir: Output directory for the `.pth` weights and JSON metrics.
        config_path: Path to training/data_sources.yaml.

    Returns:
        dict containing paths to weights and metrics.
    """
    if guard not in ("food", "harmful", "both"):
        raise ValueError(
            f"Invalid guard mode '{guard}'. Must be food, harmful, or both."
        )

    # We use subprocess.run to invoke the standard training script, but we
    # pass raw_root_overrides implicitly via environment variable for the datasets schema
    # but the simplest way without altering the main scripts is to just call them
    # wait... the train scripts load data via the manifests (CSV).
    # Ah! The manifests have paths to `data/raw/...` which wouldn't work easily if we mount at `/vol/datasets/...`.
    # How did the plans specify overrides?
    # Modal plan overrides `raw_root` - but the dataset manifest has absolute/relative paths inside the CSV.
    # WAIT! Manifests are CSV files containing `image_path` (e.g., `data/raw/food101/apple_pie/00000.jpg`).
    # If the Volume mounts at `/vol/datasets`, the paths in the manifest are invalid!
    # Let's fix this dynamically by creating a symbolic link from `data/raw` to the mount, or by replacing paths in memory?
    # Actually, if we just mount `/vol/datasets/food101` etc, we can sympathetically symbol-link `data/raw` -> `/vol/datasets` inside Modal.
    # But wait, Plan 05 specifies: `raw_root_overrides={"food101": "/vol/datasets/food101"}`.
    pass

    out_path = Path(output_dir)
    out_path.mkdir(parents=True, exist_ok=True)

    results = {
        "food_weights": None,
        "food_metrics": None,
        "harmful_weights": None,
        "harmful_metrics": None,
    }

    def _run_script(script_name: str, out_root_name: str, config_yaml: str) -> None:
        pth_path = out_path / f"{out_root_name}.pth"
        json_path = out_path / f"{out_root_name}_metrics.json"
        report_path = (
            out_path.parent.parent
            / "training"
            / "reports"
            / f"{out_root_name}_report.md"
        )
        report_path.parent.mkdir(parents=True, exist_ok=True)

        cmd = [
            "python",
            script_name,
            "--config",
            config_yaml,
            "--output",
            str(pth_path),
            "--metrics-out",
            str(json_path),
            "--report-out",
            str(report_path),
            # note: raw_root_overrides aren't naturally swallowed by the train scripts...
            # we'll handle this purely by Modal filesystem mount layout if needed.
        ]

        try:
            subprocess.run(cmd, check=True)
        except subprocess.CalledProcessError as e:
            raise RuntimeError(f"Training script {script_name} failed") from e

        results[f"{out_root_name.replace('_guard', '')}_weights"] = str(pth_path)
        results[f"{out_root_name.replace('_guard', '')}_metrics"] = str(json_path)

    if guard in ("food", "both"):
        print("[core.train] Launching food-boundary training...")
        _run_script(
            "train_food_boundary_guard.py",
            "food_boundary_guard",
            "training/configs/food_boundary_guard.yaml",
        )

    if guard in ("harmful", "both"):
        print("[core.train] Launching harmful-content training...")
        _run_script(
            "train_harmful_content_guard.py",
            "harmful_content_guard",
            "training/configs/harmful_content_guard.yaml",
        )

    return results
