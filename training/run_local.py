"""
Run guard model training locally (or on an HPC without Modal).

Usage:
    python training/run_local.py                     # train both guards
    python training/run_local.py --guard food        # food guard only
    python training/run_local.py --guard harmful     # harmful guard only
    python training/run_local.py --preflight-only    # test dataset acquisition only
    python training/run_local.py --skip-preflight    # skip acquisition, use existing data

Raw data is written to data/raw/ by default (controlled by data_sources.yaml raw_root values).
"""
import argparse
import sys
import pathlib

def main():
    root_dir = pathlib.Path(__file__).parent.parent
    sys.path.insert(0, str(root_dir))
    
    parser = argparse.ArgumentParser(description="Local guard model training")
    parser.add_argument("--guard", choices=["food", "harmful", "both"], default="both")
    parser.add_argument("--preflight-only", action="store_true")
    parser.add_argument("--skip-preflight", action="store_true")
    parser.add_argument("--output-dir", default="artifacts/weights")
    parser.add_argument("--config", default="training/data_sources.yaml")
    args = parser.parse_args()

    from training.core import preflight, train

    if not args.skip_preflight:
        print("[local] Running preflight (data acquisition if needed)...")
        # No raw_root_overrides: uses paths from data_sources.yaml directly
        preflight(config_path=args.config)
        print("[local] Preflight complete ✓")

    if args.preflight_only:
        print("[local] --preflight-only: done")
        return

    print(f"[local] Training guard={args.guard}")
    result = train(
        guard=args.guard,
        output_dir=args.output_dir,
        config_path=args.config,
    )
    print(f"[local] Complete. Artifacts: {result}")

if __name__ == "__main__":
    main()
