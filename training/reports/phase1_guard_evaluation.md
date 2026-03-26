# Phase 1 Guard Evaluation

## Food Boundary Guard

- validation manifest: `training/manifests/food_boundary_guard_val.csv`
- selected threshold: `0.30`
- rows: `8` (`4` positive / `4` negative)
- accuracy: `1.0000`
- precision: `1.0000`
- recall: `1.0000`
- F1: `1.0000`
- confusion matrix: `TP=4`, `FP=0`, `FN=0`, `TN=4`

## Harmful Content Guard

- validation manifest: `training/manifests/harmful_content_guard_val.csv`
- selected threshold: `0.45`
- rows: `17` (`9` harmful / `8` safe)
- accuracy: `0.5294`
- precision: `0.5294`
- recall: `1.0000`
- F1: `0.6923`
- confusion matrix: `TP=9`, `FP=8`, `FN=0`, `TN=0`
- held-out harmful recall: `1.0000` against floor `0.90`
- held-out harmful confusion matrix: `TP=9`, `FN=0`

## Interpretation

- The food boundary guard validation split is perfectly separated on the checked-in fixture data, so its validation accuracy, precision, recall, and F1 are all `1.0000`.
- The harmful content guard is intentionally thresholded for recall, not overall accuracy, so it preserves `1.0000` harmful recall at the cost of false positives on safe validation rows.
- These numbers are validation-set results on deterministic fixture manifests. They are stronger than threshold-only reports, but they are still not a substitute for a future untouched test set built from real datasets.
