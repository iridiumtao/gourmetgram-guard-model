# Training Manifest Contracts

Phase 1 treats proposal data policy as authoritative over roadmap drift. Harmful-content guard training includes synthetic food+weapon composites for `TRAIN-03`, not just test images.

## Artifact Layout

- `data/raw/`: downloaded Food-101, COCO, weapon-context, and template assets
- `data/intermediate/`: filtered image lists, relabeling notes, and manifest generation intermediates
- `training/manifests/`: checked-in schemas plus auditable train/validation manifests
- `artifacts/weights/`: final `.pth` checkpoints and machine-readable metrics sidecars

## Shared Row Schema

Required fields for both guards:

```text
image_path,label,split,source,synthetic,group_id,notes
```

Harmful-content synthetic positives also carry:

```text
composite_background_path,composite_food_path,composite_extra_path
```

## Food Boundary Guard Targets

- Food positives: about 2000 `Food-101` images, uniformly sampled across all 101 classes
- Non-food negatives: about 2000 `COCO` images excluding `pizza`, `hot dog`, `sandwich`, `donut`, `cake`, `broccoli`, `carrot`, `apple`, `orange`, and `banana`
- Validation split: stratified 20% holdout

## Harmful Content Guard Targets

- Harmful positives: about 600 weapon-detection images
- Harmful positives: about 400 Open Images contextual weapon scenes
- Harmful positives: about 200 COCO kitchen-knife scenes
- Harmful positives: about 400 synthetic food+weapon composites
- Safe negatives: about 2000 COCO and Food-101 scenes without weapons

Synthetic harmful examples must stay in the 15-25% band of the harmful training split. Use distinct `group_id` values and split-specific template pools so train and validation do not reuse the same synthetic assets. Histogram matching and edge blur are applied during compositing to reduce seam leakage.
