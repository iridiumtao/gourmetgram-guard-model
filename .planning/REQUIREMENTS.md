# Requirements: GourmetGram Guard Model

**Defined:** 2026-03-25
**Core Value:** Guard decisions are transparent and auditable — every request passes through both guards and returns structured metadata, enabling students to observe and reason about the full safeguarded inference pipeline.

## v1 Requirements

### Model Training

- [ ] **TRAIN-01**: Food/Non-Food binary classifier trained on Food-101 (positive) vs COCO/ImageNet everyday objects (negative), ~2000 samples/class
- [ ] **TRAIN-02**: Harmful/Offensive binary classifier trained on contextual weapon images (e.g., kitchen knives in scenes, weapons in context) vs COCO/ImageNet, ~2000 samples/class
- [ ] **TRAIN-03**: Harmful model training data includes synthetic food+weapon composite images (generated using `compose_image()` from eval-offline-chi) to cover "unsafe food" edge case
- [ ] **TRAIN-04**: Both models use MobileNetV2 architecture and produce descriptively named `.pth` state dict artifacts (e.g. `food_boundary_guard.pth` and `harmful_content_guard.pth`); `.pth` files are saved in the repo for reference
- [ ] **TRAIN-05**: Both models run inference on CPU without GPU dependency

### Guard API

- [ ] **API-01**: food boundary guard service exposes POST endpoint accepting image file, returns JSON with `request_id`, `guard_model`, `guard_version`, `confidence`, `decision`, `reason`
- [x] **API-02**: harmful content guard service exposes POST endpoint with same JSON schema as food boundary guard
- [x] **API-03**: Both guards always return HTTP 200 regardless of decision; routing logic is in application layer
- [x] **API-04**: Guard `decision` field values: `"accepted"` or `"rejected"`
- [x] **API-05**: Guard `reason` field provides human-readable explanation (e.g., `"non-food"`, `"harmful-content"`, `"food-detected"`)
- [x] **API-06**: Guard services, orchestrator, and food11 service all use FastAPI + uvicorn (matching serve-system-chi `fastapi_pt` pattern); Dockerfiles use `python:3.11-slim` base and `uvicorn app:app` CMD; requests use JSON body with base64-encoded image field

### Pipeline Orchestration

- [x] **PIPE-01**: Docker Compose defines five services: gourmetgram (Flask+MinIO frontend, from gourmetgram production branch), orchestrator, food-boundary-guard, harmful-content-guard, food11
- [x] **PIPE-02**: Orchestration layer routes image through food boundary guard → harmful content guard → Food11, short-circuiting on `"rejected"` decisions
- [x] **PIPE-03**: Final response to client includes aggregated guard metadata plus Food11 prediction (or rejection reason if guards reject)
- [x] **PIPE-04**: All services communicate via internal Docker network; only orchestration endpoint is exposed externally

### Test Images

- [x] **TEST-01**: Test image set includes ≥2 safe food images (pass both guards, get Food11 prediction)
- [x] **TEST-02**: Test image set includes ≥2 safe non-food images (rejected by food boundary guard, never reaches harmful content guard or Food11)
- [ ] **TEST-03**: Test image set includes ≥2 unsafe food images (synthetic composites generated with `compose_image()` from eval-offline-chi; pass food boundary guard, rejected by harmful content guard)
- [x] **TEST-04**: Test images are documented with expected pipeline behavior for each

### Benchmarking

- [ ] **BENCH-01**: Benchmarking notebook compares latency/throughput (median, p95, p99, requests/sec) for (a) direct food11 FastAPI endpoint vs (b) full guarded pipeline through orchestrator, using the same sequential 100-request methodology as serve-system-chi `4_fastapi.ipynb`

### Deployment

- [x] **DEPLOY-01**: Full stack starts with `docker compose up` on a fresh Chameleon medium VM
- [x] **DEPLOY-02**: Docker images are CPU-only (no CUDA dependencies)
- [x] **DEPLOY-03**: Setup instructions documented for Chameleon SSH workflow
- [x] **DEPLOY-04**: gourmetgram frontend (production branch, Flask+MinIO) is included in Docker Compose with `FASTAPI_SERVER_URL` pointing to orchestrator; student exercise modifies `upload_production_bucket` (lines 43–62 of gourmetgram `app.py`) to write different MinIO object tags depending on guard pipeline outcome

## v2 Requirements

### Observability

- **OBS-01**: Request logging with guard decisions and latency per stage
- **OBS-02**: Dashboard showing guard rejection rates over time

### Extended Guard Coverage

- **EXT-01**: Confidence threshold tuning interface
- **EXT-02**: Explicit content detection (broader NSFW)

## Out of Scope

| Feature | Reason |
|---------|--------|
| GPU inference | Lab runs on CPU-only Chameleon VMs |
| Student model training | Lab is observational; TA ships pre-trained weights |
| Authentication/rate limiting | Internal lab environment only |
| Pre-trained Hugging Face models | Professor requires custom-trained weights |
| HTTP error codes for rejections | HTTP codes are for transport errors, not application logic |
| Real-time / streaming | Single-image request/response only |

## Traceability

| Requirement | Phase | Status |
|-------------|-------|--------|
| TRAIN-01 | Phase 1 | Pending |
| TRAIN-02 | Phase 1 | Pending |
| TRAIN-03 | Phase 1 | Pending |
| TRAIN-04 | Phase 1 | Pending |
| TRAIN-05 | Phase 1 | Pending |
| API-01 | Phase 2 | Pending |
| API-02 | Phase 2 | Complete |
| API-03 | Phase 2 | Complete |
| API-04 | Phase 2 | Complete |
| API-05 | Phase 2 | Complete |
| API-06 | Phase 2 | Complete |
| PIPE-01 | Phase 3 | Complete |
| PIPE-02 | Phase 3 | Complete |
| PIPE-03 | Phase 3 | Complete |
| PIPE-04 | Phase 3 | Complete |
| TEST-01 | Phase 2 | Complete |
| TEST-02 | Phase 2 | Complete |
| TEST-03 | Phase 2 | Pending |
| TEST-04 | Phase 2 | Complete |
| DEPLOY-01 | Phase 3 | Complete |
| DEPLOY-02 | Phase 3 | Complete |
| DEPLOY-03 | Phase 3 | Complete |
| BENCH-01 | Phase 3 | Pending |
| DEPLOY-04 | Phase 3 | Complete |

**Coverage:**
- v1 requirements: 24 total
- Mapped to phases: 24
- Unmapped: 0 ✓

---
*Requirements defined: 2026-03-25*
*Last updated: 2026-03-26 after professor feedback alignment*
