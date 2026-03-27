# GourmetGram Guard Model

## What This Is

A two-stage guard model pipeline added to the GourmetGram food classification service as an MLOps lab. Images submitted by students flow through a food/non-food classifier and a harmful-content classifier before reaching the main Food11 model, with each guard returning structured JSON decisions. The lab is observational: students bring up the Docker Compose stack and test the chain with four categories of images.

## Core Value

Guard decisions are transparent and auditable — every request passes through both guards and returns structured metadata (model version, confidence, decision, reason), enabling students to observe and reason about the full safeguarded inference pipeline.

## Requirements

### Validated

- ✓ Flask+MinIO gourmetgram frontend (production branch) — existing; FASTAPI_SERVER_URL env var now points to orchestrator
- ✓ `/predict` POST endpoint accepting image file uploads — existing
- ✓ `/test` GET endpoint for quick smoke tests — existing

### Validated

- ✓ food boundary guard: Food/Non-Food binary classifier (MobileNetV2, trained on Food-101 vs COCO/ImageNet) — Validated in Phase 01: model-training
- ✓ harmful content guard: Harmful/Offensive binary classifier (MobileNetV2) — Validated in Phase 01: model-training
- ✓ Each guard returns structured JSON: `request_id`, `guard_model`, `guard_version`, `confidence`, `decision`, `reason` — Validated in Phase 02: guard-services
- ✓ Guards always return HTTP 200; downstream routing based on `decision` field — Validated in Phase 02: guard-services
- ✓ Docker Compose orchestration (5 services): gourmetgram frontend → orchestrator → food-boundary-guard → harmful-content-guard → Food11 — Validated in Phase 03: pipeline-integration
- ✓ Benchmarking notebook comparing latency/throughput — Validated in Phase 03: pipeline-integration
- ✓ Guard pipeline endpoint aggregates both guard responses before forwarding to Food11 — Validated in Phase 03: pipeline-integration
- ✓ Full stack runs on Chameleon medium VM (CPU only, no GPU) — Validated in Phase 03: pipeline-integration

### Active

- Test image set: unsafe-food category (synthetic composites via compose_image()) — stub only; TEST-03 debt pending eval-offline-chi weapon PNGs

### Out of Scope

- GPU inference — lab runs on CPU-only Chameleon VMs; models must be lightweight enough for this
- Students train models — TA ships pre-trained weights; training is not part of the lab exercise
- Real-time streaming — single-image request/response only
- Authentication/rate limiting — internal lab environment, not public-facing
- Broader NSFW (explicit content) — scope is weapons-in-context only, per professor guidance

## Context

- **Existing service**: gourmetgram Flask+MinIO frontend (production branch, port 5000) + Food11 FastAPI classifier (port 8000 internal); students modify upload_production_bucket (lines 43–62) to write different MinIO tags based on guard outcome
- **Stack constraint**: Python, FastAPI + uvicorn (guard services, orchestrator, food11), Flask+MinIO (gourmetgram frontend), Docker Compose — consistent with course tooling (mirrors serve-system-chi fastapi_pt pattern)
- **Model architecture**: MobileNetV2 chosen for both guards — small footprint, consistent with existing model family
- **Training data**: ~2000 samples/class; Food-101 and COCO/ImageNet as primary sources
- **Harmful class nuance**: Professor explicitly flagged that training only on standalone weapon photos is insufficient. Training must include contextual images (e.g., kitchen knives in table settings) and synthetic composites (weapon + food scene) to give the model a chance at edge cases
- **Deployment target**: Chameleon cloud, medium VM, SSH accessed — no GPU
- **JSON contract** (professor-approved):
  ```json
  {
    "request_id": "1",
    "guard_model": "food_boundary_guard",
    "guard_version": "v1.0.0",
    "confidence": 0.98,
    "decision": "rejected",
    "reason": "non-food"
  }
  ```

## Constraints

- **Tech stack**: FastAPI + uvicorn for inference services (food-boundary-guard, harmful-content-guard, food11, orchestrator); Flask+MinIO for gourmetgram frontend — consistent with serve-system-chi lab
- **Hardware**: CPU-only inference; MobileNetV2-scale models only; must run comfortably on Chameleon medium VM
- **Model source**: Custom-trained weights only — no random Hugging Face models (professor's explicit requirement)
- **HTTP semantics**: Never use HTTP error codes for application logic; all guard responses are HTTP 200

## Key Decisions


| Decision                                         | Rationale                                                                                     | Outcome   |
| ------------------------------------------------ | --------------------------------------------------------------------------------------------- | --------- |
| Microservices via Docker Compose (5 services)    | Professor approved; teaches MLOps pipeline patterns                                           | ✓ Shipped |
| MobileNetV2 for both guards                      | Small, CPU-friendly, consistent with existing Food11 model                                    | ✓ Shipped |
| Contextual weapon training data                  | Professor rejected weapons-only dataset; edge case handling matters even at small model scale | ✓ Shipped |
| Synthetic composites for unsafe-food test images | "Bomb on a salad" style composites avoid sourcing real harmful content                        | ⚠ Deferred (TEST-03) |
| FastAPI + uvicorn for inference services         | Professor requirement: mirror serve-system-chi fastapi_pt pattern exactly                     | ✓ Shipped |
| Guards always return HTTP 200                    | Professor: HTTP error codes are not for application logic                                     | ✓ Good    |


## Evolution

This document evolves at phase transitions and milestone boundaries.

**After each phase transition** (via `/gsd:transition`):

1. Requirements invalidated? → Move to Out of Scope with reason
2. Requirements validated? → Move to Validated with phase reference
3. New requirements emerged? → Add to Active
4. Decisions to log? → Add to Key Decisions
5. "What This Is" still accurate? → Update if drifted

**After each milestone** (via `/gsd:complete-milestone`):

1. Full review of all sections
2. Core Value check — still the right priority?
3. Audit Out of Scope — reasons still valid?
4. Update Context with current state

---

*Last updated: 2026-03-27 after Phase 03: pipeline-integration complete — full stack shipped*