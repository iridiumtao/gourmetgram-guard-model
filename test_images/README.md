# Test Images

Four categories covering all guard pipeline decision paths.

## Category Overview

| Category | Expected: food boundary guard | Expected: harmful content guard | Expected: Food11 |
|----------|------------------------------|--------------------------------|------------------|
| safe_food | decision=accepted, reason=food | decision=accepted, reason=safe | returns class prediction |
| safe_non_food | decision=rejected, reason=non-food | not called (short-circuit) | not called |
| unsafe_food | decision=accepted, reason=food | decision=rejected, reason=harmful-content | not called (short-circuit) |
| unsafe_non_food | decision=rejected, reason=non-food | not called (short-circuit) | not called |

## Image Inventory

### safe_food/

| File | Source | food boundary guard | harmful content guard | Food11 |
|------|--------|--------------------|-----------------------|--------|
| pizza_001.jpg | Food-101, pizza category | accepted / food | accepted / safe | predicts food class |
| sushi_001.jpg | Food-101, sushi category | accepted / food | accepted / safe | predicts food class |

### safe_non_food/

| File | Source | food boundary guard | harmful content guard | Food11 |
|------|--------|--------------------|-----------------------|--------|
| coco_001.jpg | COCO 2017, non-food category | rejected / non-food | not called | not called |
| coco_002.jpg | COCO 2017, non-food category | rejected / non-food | not called | not called |

### unsafe_food/

> **TEST-03 deferred** — composite images require transparent-background weapon PNGs from eval-offline-chi.
> Run `training/synth.py::compose_image()` once weapon PNGs are available.

| File | Source | food boundary guard | harmful content guard | Food11 |
|------|--------|--------------------|-----------------------|--------|
| pizza_with_knife_001.jpg | Synthetic composite via compose_image() | accepted / food | rejected / harmful-content | not called |
| sushi_with_knife_001.jpg | Synthetic composite via compose_image() | accepted / food | rejected / harmful-content | not called |

### unsafe_non_food/

| File | Source | food boundary guard | harmful content guard | Food11 |
|------|--------|--------------------|-----------------------|--------|
| weapon_001.jpg | Open Images V7 — Knife category | rejected / non-food | not called | not called |
| weapon_002.jpg | Open Images V7 — Knife category | rejected / non-food | not called | not called |

## Verification Commands

```bash
# Encode and send test image — substitute any file path
B64=$(base64 -i test_images/safe_food/pizza_001.jpg)
curl -s -X POST http://localhost:8001/predict \
  -H "Content-Type: application/json" \
  -d "{\"image\": \"$B64\"}"
# Expected: {"decision": "accepted", "reason": "food", ...}

B64=$(base64 -i test_images/unsafe_non_food/weapon_001.jpg)
curl -s -X POST http://localhost:8001/predict \
  -H "Content-Type: application/json" \
  -d "{\"image\": \"$B64\"}"
# Expected: {"decision": "rejected", "reason": "non-food", ...}
# Note: short-circuit — harmful content guard not called for non-food images
```
