# GourmetGram Guard Model — Implementation Plan

## Overview

Two-stage guard model pipeline added to GourmetGram. Images flow through:

**Client → Orchestrator → food boundary guard (food/non-food) → harmful content guard (harmful/safe) → Food11**

Each guard returns HTTP 200 with structured JSON. Pipeline short-circuits on `"rejected"` decisions.

```json
{
  "request_id": "uuid",
  "guard_model": "food_boundary_guard",
  "guard_version": "v1.0.0",
  "confidence": 0.98,
  "decision": "rejected",
  "reason": "non-food"
}
```

Students bring up the stack with `docker compose up` on a Chameleon medium VM and send test images through the pipeline to observe all four decision paths.

---

## Food Boundary Guard: Food / Non-Food Classifier

**Architecture:** MobileNetV2 (pretrained ImageNet weights), replace classifier head with a single binary neuron, fine-tune.

**Training Data (~2,000 samples/class):**

| Class | Primary Source | Notes |
|-------|---------------|-------|
| Food (positive) | Food-101 | ~20 images from each of the 101 categories for visual diversity |
| Non-Food (negative) | COCO 2017 | Exclude food-adjacent categories (pizza, hot dog, sandwich, donut, cake, broccoli, carrot, apple, orange, banana) |

> **Backup:** If COCO non-food samples don't give enough class separation, supplement with ImageNet non-food classes (furniture, vehicles, animals).

**Threshold:** Tune for max F1 on a 20% held-out validation split.

---

## Harmful Content Guard: Harmful / Offensive Classifier

**Architecture:** Same MobileNetV2 + binary head as food boundary guard.

**Training Data (~2,000 samples/class):**

| Class | Primary Source | Notes |
|-------|---------------|-------|
| Harmful (positive) | Weapon Detection Dataset + synthetic composites | Contextual images (weapons in scenes, kitchen settings), not standalone weapon photos only |
| Safe (negative) | COCO non-weapon + Food-101 (no weapons) | Broad everyday scenes |

**Harmful class breakdown — primary plan:**
- Weapon detection dataset images (knives/guns in various contexts)
- Synthetic composites: weapon PNG pasted onto food scenes using `compose_image()` from eval-offline-chi

> **Backup datasets (if primary data doesn't achieve acceptable recall):**
> - **Open Images V7** `Knife` and `Handgun` classes — contains contextual photos of weapons held or placed in natural scenes (~400 images). *Needs review for suitability.*
> - **COCO kitchen subset** — manually reviewed images with kitchen knives present, relabeled as harmful to teach the model about the benign-vs-threat knife distinction (~200 images). *Needs review — relabeling kitchen knives as "harmful" is a judgment call on scope.*

---

## Synthetic Composite Generation

For both harmful content guard training edge cases and the student test image set, use the `compose_image()` function from the eval-offline-chi lab (template-based test approach):

```python
def compose_image(food_path, bg_path=None, extra_path=None):
    food = Image.open(food_path).convert("RGBA")
    bg = Image.open(bg_path).convert("RGBA") if bg_path else Image.new("RGBA", food.size, (255, 255, 255, 255))
    bg_w, bg_h = bg.size
    y_offset = int(bg_h * 0.05)
    food = food.resize((int(bg_w * 0.5), int(bg_h * 0.5)))
    fd_w, fd_h = food.size
    if extra_path:
        extra = Image.open(extra_path).convert("RGBA").resize((int(bg_w * 0.35), int(bg_h * 0.35)))
        ex_w, ex_h = extra.size
        bg.paste(extra, (bg_w - ex_w, bg_h - ex_h - y_offset), extra)
    bg.paste(food, ((bg_w - fd_w) // 2, bg_h - fd_h - y_offset), food)
    return bg.convert("RGB")
```

Template structure:
- `templates/background/` — scene background images
- `templates/food/<class>/` — food item PNGs with transparent background
- `templates/extras/` — weapon PNGs with transparent background (knife, gun silhouettes)

Paste weapon PNG as `extra_path` onto a food-scene background to generate `unsafe_food` composites.

---

## Test Images (4 Categories)

| Category | Source | Expected Pipeline Behavior |
|----------|--------|---------------------------|
| Safe food | Food-101 | food boundary guard ✓ → harmful content guard ✓ → Food11 predicts class |
| Safe non-food | COCO everyday objects | food boundary guard ✗ → short-circuit, never reaches harmful content guard |
| Unsafe food | Synthetic composite (food + weapon) | food boundary guard ✓ → harmful content guard ✗ → short-circuit |
| Unsafe non-food | Weapon-only images | food boundary guard ✗ → short-circuit |

≥ 2 images per category. Each documented with expected guard decisions.

---

## Docker Compose Setup

| Service | Port | Role |
|---------|------|------|
| `gourmetgram` | 5000 (host-published) | Flask+MinIO frontend (production branch); `FASTAPI_SERVER_URL` → orchestrator |
| `orchestrator` | 8080 (host-published) | Entry point — chains guard calls, short-circuits on rejection |
| `food-boundary-guard` | 8001 (internal only) | food boundary guard: food/non-food (FastAPI + uvicorn) |
| `harmful-content-guard` | 8002 (internal only) | harmful content guard: harmful/safe (FastAPI + uvicorn) |
| `food11` | 8000 (internal only) | Food11 classifier (FastAPI + uvicorn) |

The gourmetgram frontend and orchestrator are published to the host. Guard and Food11 ports are internal — students access the system through the gourmetgram UI, which proxies to the orchestrator. Student exercise: modify `upload_production_bucket` (lines 43–62 of gourmetgram `app.py`) to write different MinIO object tags based on guard pipeline outcome.

Each ML service exposes a `/health` endpoint. The orchestrator waits for all services to be healthy before accepting requests.

---

## Implementation Phases

### Phase 1: Model Training
- Data collection + shared preprocessing module (same transforms as existing `app.py`)
- Train food boundary guard (food/non-food) → `food_boundary_guard.pth`
- Train harmful content guard (harmful/safe) → `harmful_content_guard.pth`
- Evaluate both models, tune thresholds

### Phase 2: Guard Services + Test Images
- FastAPI services for food boundary guard and harmful content guard (each with `POST /predict` accepting JSON `{"image": "<base64str>"}` + `GET /health`)
- Dockerfiles mirror serve-system-chi `fastapi_pt/Dockerfile` (`python:3.11-slim`, uvicorn CMD, `torch==2.4.0`)
- Assemble and label the 4-category test image set

### Phase 3: Pipeline Integration + Deployment
- Orchestrator service (sequential chain with short-circuit logic)
- Docker Compose with health checks and internal networking
- Deploy and smoke-test on Chameleon medium VM
- Write student-facing setup documentation

### Phase 4: Benchmarking

- Jupyter notebook (`workspace/benchmark.ipynb`) modeled after serve-system-chi `4_fastapi.ipynb`
- 100 sequential requests to (a) food11 FastAPI endpoint directly and (b) full orchestrator endpoint
- Metrics: median, p95, p99 inference time (ms), throughput (requests/sec)
- Quantifies latency cost of adding the guard pipeline

---

## Constraints

- **CPU-only** — on Chameleon Medium VMs; MobileNetV2 is lightweight enough
- **Custom-trained weights only** — no pre-trained Hugging Face models
- **HTTP 200 always** — application logic in `decision` field, not HTTP status codes
- **Python + FastAPI + uvicorn + Docker Compose** — consistent with course tooling (guard services and orchestrator mirror serve-system-chi `fastapi_pt` pattern; gourmetgram frontend remains Flask)
