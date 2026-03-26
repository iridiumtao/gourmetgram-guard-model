"""
Run guard model training on Modal A100.

Usage:
    modal run training/run_modal.py                     # train both guards
    modal run training/run_modal.py --guard food        # food guard only
    modal run training/run_modal.py --guard harmful     # harmful guard only
    modal run training/run_modal.py --preflight-only    # test dataset acquisition only
"""
import modal
import pathlib

# --------------------------------------------------------------------------- #
# Modal app and persistent Volume
# --------------------------------------------------------------------------- #
app = modal.App("gourmetgram-guard-training")

# Persistent volume — datasets are downloaded once and reused across runs.
# First run: preflight fills the volume (~4-6GB). Subsequent runs: instant.
dataset_volume = modal.Volume.from_name(
    "gourmetgram-datasets", create_if_missing=True
)
VOL_MOUNT = "/vol/datasets"

# Map data_sources.yaml `raw_root` keys → Volume paths
RAW_ROOT_OVERRIDES = {
    "food101":              f"{VOL_MOUNT}/food101",
    "coco_nonfood":         f"{VOL_MOUNT}/coco_nonfood",
    "openimages_weapons":   f"{VOL_MOUNT}/openimages_weapons",
}

# Where to write .pth and metrics inside the container (committed back locally)
OUTPUT_DIR = "/tmp/guard_weights"

# --------------------------------------------------------------------------- #
# Container image — mirrors pyproject.toml deps
# --------------------------------------------------------------------------- #
image = (
    modal.Image.debian_slim(python_version="3.11")
    .pip_install(
        "torch>=2.4.0",
        "torchvision>=0.19.0",
        "Pillow",
        "tqdm",
        "pyyaml",
        "datasets",
        "pycocotools",
        "requests",
    )
)

# --------------------------------------------------------------------------- #
# Training function
# --------------------------------------------------------------------------- #
@app.function(
    image=image,
    gpu="A100",
    timeout=3600,               # 1 hour; adjust if needed
    volumes={VOL_MOUNT: dataset_volume},
    mounts=[
        # Mount the local project into the container so core.py and scripts/ are available
        modal.Mount.from_local_dir(".", remote_path="/workspace"),
    ],
)
def run_training(guard: str = "both", preflight_only: bool = False):
    """Execute preflight (dataset acquisition) then training on A100."""
    import sys, pathlib, os
    sys.path.insert(0, "/workspace")
    os.chdir("/workspace")

    # The existing manifest points to `data/raw/*`. We can symlink to VOL_MOUNT to avoid changing manifests:
    data_raw = pathlib.Path("data/raw")
    if data_raw.exists() and not data_raw.is_symlink():
         import shutil
         shutil.rmtree(data_raw, ignore_errors=True)
    if not data_raw.exists():
         data_raw.parent.mkdir(parents=True, exist_ok=True)
         os.symlink(VOL_MOUNT, str(data_raw))

    from training.core import preflight, train

    print(f"[modal] Starting preflight — Volume mount: {VOL_MOUNT}")
    preflight(raw_root_overrides=RAW_ROOT_OVERRIDES)
    print("[modal] Preflight complete ✓")
    
    # ensure data changes persist before training
    dataset_volume.commit()

    if preflight_only:
        print("[modal] --preflight-only: skipping training")
        return {}

    print(f"[modal] Starting training — guard={guard}")
    result = train(
        guard=guard,
        raw_root_overrides=RAW_ROOT_OVERRIDES,
        output_dir=OUTPUT_DIR,
    )
    print(f"[modal] Training complete: {result}")
    return result


# --------------------------------------------------------------------------- #
# Local entrypoint — runs in the current process, submits to Modal
# --------------------------------------------------------------------------- #
@app.local_entrypoint()
def main(guard: str = "both", preflight_only: bool = False):
    import json, shutil, pathlib

    result = run_training.remote(guard=guard, preflight_only=preflight_only)

    if result:
        # Download weights from Modal's /tmp to local artifacts/weights/
        local_weights = pathlib.Path("artifacts/weights")
        local_weights.mkdir(parents=True, exist_ok=True)
        print(f"[local] Training result: {json.dumps(result, indent=2)}")
        print(f"[local] Weights written to container at {OUTPUT_DIR}")
        print("[local] To retrieve weights, use: modal volume get gourmetgram-datasets or mount the volume")
        # NOTE: Modal /tmp is ephemeral; for production, write to the volume:
        # Use dataset_volume.listdir() or copy to a results volume.
        # Plan 06 handles downloading the actual artifacts.
