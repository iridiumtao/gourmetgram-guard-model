---
phase: 01-model-training
plan: "06"
status: complete
completed: "2026-03-26"
one_liner: "Both guard models trained on Modal A100 and committed — food guard F1=0.9945, harmful guard recall=0.957."
---

# Plan 06 Summary — Modal A100 Training

## What Was Done

Ran actual training for both binary guard classifiers on Modal A100 GPU via `training/run_modal.py`.

### Food Boundary Guard
- **Data:** 4000 train (Food-101 2000 + COCO non-food 2000), 4000 val
- **Config:** MobileNetV2, batch=32, lr=1e-4, 15 epochs
- **Result:** val F1=0.9945, val recall=0.9945, threshold=0.45
- **Device:** cuda (A100)
- **Artifact:** `artifacts/weights/food_boundary_guard.pth` ✓

### Harmful Content Guard
- **Data:** 2000 train (1000 OpenImages weapons + 1000 COCO/food101 safe), 1253 val
- **Config:** MobileNetV2, batch=32, lr=1e-4, 15 epochs
- **Result:** val recall=0.957, held_out_harmful_recall=0.957, F1=0.875, threshold=0.70
- **Device:** cuda (A100)
- **Artifact:** `artifacts/weights/harmful_content_guard.pth` ✓

## Issues Encountered and Fixed

- First food guard run produced degenerate model (loss ≈ ln(2)) — batch_size=8 too small; fixed with batch=32, lr=1e-4, epochs=15
- Modal staging mount path was wrong (`data/modal_staging` vs `data/modal_staging/data/raw`) — fixed
- Harmful guard fixtures were AI-generated placeholders — replaced with real Open Images V7 data (1253 images: Knife/Handgun/Shotgun); S3 URL fixed for dead Flickr links
- Harmful guard training script hardcoded `require_harmful_content_fields=True` — changed to False for real data
- Harmful manifest safe images not in staging dir — hard-linked 1910 additional images

## Known Gaps (deferred)

- **TRAIN-03 partial:** Synthetic food+weapon composites via `compose_image()` not yet generated for training data. `training/synth.py` has the function ready. Template PNGs (transparent weapon silhouettes) not yet sourced from eval-offline-chi. Deferred — model meets recall floor without them.
- TEST-03 unsafe food test images will be generated in Phase 2 using `compose_image()`.

## Key Artifacts

| File | Description |
|------|-------------|
| `artifacts/weights/food_boundary_guard.pth` | Food/non-food classifier |
| `artifacts/weights/food_boundary_guard_metrics.json` | F1=0.9945, threshold=0.45 |
| `artifacts/weights/harmful_content_guard.pth` | Harmful/safe classifier |
| `artifacts/weights/harmful_content_guard_metrics.json` | recall=0.957, threshold=0.70 |
| `training/run_modal.py` | Modal A100 training entrypoint |
| `training/synth.py` | `compose_image()` ready for Phase 2 TEST-03 |
