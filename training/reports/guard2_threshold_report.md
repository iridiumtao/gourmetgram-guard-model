# Guard 2 Threshold Report

## Held-out recall

- held-out harmful recall: 1.0000
- recall floor target: 0.90

## Selected threshold

- selected threshold: 0.45

## Validation precision / recall / F1

- precision: 0.5294
- recall: 1.0000
- F1: 0.6923

## Synthetic validation

- synthetic validation notes: held-out synthetic rows remain isolated by split-specific group_id values and the training path uses build_guard2_train_transform() with RandomErasing(p=0.3).

## Device

- device: cpu
- run mode: full
- train rows: 46
- val rows: 17
- local MPS availability: unavailable on this machine
- Modal route: not used in this environment
- final route: local CPU fallback on deterministic fixtures

## Artifact paths

- weights: `artifacts/weights/harmful_classifier.pth`
- metrics: `artifacts/weights/harmful_classifier_metrics.json`
- report: `training/reports/guard2_threshold_report.md`
