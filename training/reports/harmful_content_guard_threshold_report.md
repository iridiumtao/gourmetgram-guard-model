# Harmful Content Guard Threshold Report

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

- synthetic validation notes: held-out synthetic rows remain isolated by split-specific group_id values and the training path uses build_harmful_content_train_transform() with RandomErasing(p=0.3).

## Device

- device: cpu
- run mode: full
- train rows: 46
- val rows: 17

## Artifact paths

- weights: `artifacts/weights/harmful_content_guard.pth`
- metrics: `artifacts/weights/harmful_content_guard_metrics.json`
- report: `training/reports/harmful_content_guard_threshold_report.md`
