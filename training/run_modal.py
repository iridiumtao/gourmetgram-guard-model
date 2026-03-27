"""
Run guard model training on Modal A100.

Usage:
    modal run training/run_modal.py                 # train both guards
    modal run training/run_modal.py --guard food    # food guard only
    modal run training/run_modal.py --guard harmful # harmful guard only
"""

import modal
import pathlib

app = modal.App("gourmetgram-guard-training")

OUTPUT_DIR = "/tmp/guard_weights"

image = (
    modal.Image.debian_slim(python_version="3.11")
    .pip_install(
        "torch>=2.4.0",
        "torchvision>=0.19.0",
        "Pillow",
        "tqdm",
        "pyyaml",
    )
    # Embed project code; exclude data/ (large) and other non-essential dirs
    .add_local_dir(
        ".",
        remote_path="/workspace",
        ignore=["data/", ".git/", "__pycache__/", ".venv/", "*.pyc"],
    )
    # Embed only the 8000 manifest-referenced images (~400MB, hard-linked staging)
    .add_local_dir("data/modal_staging/data/raw", remote_path="/workspace/data/raw")
    # Embed real weapon images for harmful content guard (~1253 images)
    .add_local_dir(
        "data/raw/openimages_weapons",
        remote_path="/workspace/data/raw/openimages_weapons",
    )
)


@app.function(image=image, gpu="A100", timeout=3600)
def run_training(guard: str = "both") -> dict:
    """Train guard models on A100 using pre-staged manifest images."""
    import sys, os, pathlib as pl

    sys.path.insert(0, "/workspace")
    os.chdir("/workspace")

    from training.core import train

    print(f"[modal] Training guard={guard}")
    result = train(guard=guard, output_dir=OUTPUT_DIR)
    print(f"[modal] Done: {result}")

    # Return file bytes so main() can write them locally
    out = {}
    for key, path in (result or {}).items():
        if path:
            p = pl.Path(path)
            if p.exists():
                out[key] = {"path": p.name, "data": p.read_bytes()}
    return out


@app.local_entrypoint()
def main(guard: str = "both"):
    import json

    result = run_training.remote(guard=guard)

    local_weights = pathlib.Path("artifacts/weights")
    local_weights.mkdir(parents=True, exist_ok=True)

    if result:
        for key, payload in result.items():
            if isinstance(payload, dict) and "data" in payload:
                out_path = local_weights / payload["path"]
                out_path.write_bytes(payload["data"])
                print(
                    f"[local] Saved: {out_path} ({out_path.stat().st_size / 1e6:.1f} MB)"
                )
        print(f"[local] All artifacts in: {local_weights}")
    else:
        print("[local] No result returned from training.")
