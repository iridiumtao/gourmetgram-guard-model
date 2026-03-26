# Food Boundary Guard Threshold Report

## Run Provenance

- run mode: full
- device: cpu
- train manifest: training/manifests/food_boundary_guard_train.csv
- val manifest: training/manifests/food_boundary_guard_val.csv
- weights path: artifacts/weights/food_boundary_guard.pth
- metrics path: artifacts/weights/food_boundary_guard_metrics.json

## Dataset Notes

- Positive rows come from Food-101 style data with `label=1`.
- Negative rows come from COCO-style non-food fixtures with `label=0` and food-adjacent categories excluded.
- Validation preserves the planned 20% split in the checked-in deterministic fixture fallback.
- train rows: 32
- val rows: 8

## Selected Threshold

- threshold: 0.30

## Validation Metrics

- precision: 1.0000
- recall: 1.0000
- F1: 1.0000

## Artifact Paths

- weights path: artifacts/weights/food_boundary_guard.pth
- metrics path: artifacts/weights/food_boundary_guard_metrics.json
- report path: training/reports/food_boundary_guard_threshold_report.md
