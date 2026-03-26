# Guard 1 Threshold Report

## Run Provenance

- run mode: full
- device: cpu
- train manifest: training/manifests/guard1_train.csv
- val manifest: training/manifests/guard1_val.csv
- weights path: artifacts/weights/food_classifier.pth
- metrics path: artifacts/weights/food_classifier_metrics.json

## Dataset Notes

- Positive rows come from Food-101 style data with `label=1`.
- Negative rows come from COCO-style non-food fixtures with `label=0` and food-adjacent categories excluded.
- Validation preserves the planned 20% split in the checked-in deterministic fixture fallback.
- train rows: 32
- val rows: 8

## Selected Threshold

- threshold: 0.30

## Validation Metrics

- precision: 0.5000
- recall: 1.0000
- F1: 0.6667

## Execution Route

- local MPS availability: unavailable on this machine
- Modal route: not used in this environment
- final route: local CPU fallback on deterministic fixtures

## Artifact Paths

- weights path: artifacts/weights/food_classifier.pth
- metrics path: artifacts/weights/food_classifier_metrics.json
- report path: training/reports/guard1_threshold_report.md
