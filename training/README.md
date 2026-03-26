# Training Foundation

This package holds the shared Phase 1 training foundation for the food-boundary and harmful-content MobileNetV2 guards.

## Environment

- Python 3.11
- `torch==2.5.1+cpu`
- `torchvision==0.20.1+cpu`
- Apple Silicon smoke runs can use `mps` when available
- Modal is the recommended fallback when local MPS is unavailable or too slow for full training

```bash
uv python install 3.11
uv venv --python 3.11
source .venv/bin/activate
uv pip install -r requirements.txt pycocotools==2.0.11 tqdm==4.67.3
uv pip install modal==1.3.5
```

## Shared Guarantees

- `training/preprocess.py` mirrors the serving transform in `app.py`: `Resize(256)`, `CenterCrop(224)`, `ToTensor()`, then ImageNet normalization
- `training/runtime.py` keeps checkpoint loading CPU-safe with `torch.load(..., map_location=torch.device("cpu"), weights_only=True)`
- `training/manifests/README.md` documents the proposal-authoritative harmful-content composite policy and leakage controls

## Smoke Commands

```bash
python -m compileall training
python -c "from training.preprocess import INFERENCE_TRANSFORM; from training.modeling import build_binary_mobilenet; from training.runtime import pick_device; print(INFERENCE_TRANSFORM); print(build_binary_mobilenet().__class__.__name__); print(pick_device('auto'))"
```

## Full Training Paths

- Local Apple Silicon path: run the guard training entrypoint with `--device mps`
- Modal fallback path: run the same entrypoint through `modal run ... --device cuda` and copy artifacts back into `artifacts/weights/`

## Evaluation Evidence

- `python evaluate_phase1_guards.py` reruns both trained checkpoints on their validation manifests and writes a combined report.
- Output JSON: `artifacts/weights/phase1_guard_evaluation.json`
- Output Markdown: `training/reports/phase1_guard_evaluation.md`
- This is the repo's current source of truth for professor-facing Phase 1 metrics such as accuracy, precision, recall, F1, confusion matrix counts, and harmful held-out recall.
