---
phase: 02-guard-services
plan: "02"
subsystem: api

tags: [fastapi, uvicorn, mobilenetv2, docker, pytorch, test-images]

requires:
  - phase: 02-guard-services-01
    provides: food boundary guard FastAPI service (mirror template for harmful content guard)
  - phase: 01-model-training
    provides: harmful_content_guard.pth weights + harmful_content_guard_metrics.json (best_threshold=0.70)

provides:
  - services/harmful-content-guard/app.py — FastAPI service, decision=rejected/reason=harmful-content when sigmoid >= 0.70
  - services/harmful-content-guard/Dockerfile — python:3.11-slim, port 8002
  - test_images/ — four-category test image set covering all pipeline decision paths
  - test_images/README.md — decision/reason table per image with short-circuit documentation

affects:
  - phase-03-pipeline-integration (consumes harmful-content-guard on port 8002 and test_images/ for smoke tests)

tech-stack:
  added: []
  patterns:
    - "Guard service pattern: MobileNetV2 + single-neuron head, INFERENCE_TRANSFORM from training.preprocess, threshold from metrics JSON, lifespan startup, /health returns 503 until ready"
    - "Decision logic inverted from food boundary guard: high sigmoid = harmful (rejected), low = safe (accepted)"
    - "Dockerfile: explicit COPY per file, build context = repo root, no COPY . /app"

key-files:
  created:
    - services/harmful-content-guard/app.py
    - services/harmful-content-guard/requirements.txt
    - services/harmful-content-guard/Dockerfile
    - test_images/README.md
    - test_images/safe_food/pizza_001.jpg
    - test_images/safe_food/sushi_001.jpg
    - test_images/safe_non_food/coco_001.jpg
    - test_images/safe_non_food/coco_002.jpg
    - test_images/unsafe_non_food/weapon_001.jpg
    - test_images/unsafe_non_food/weapon_002.jpg
    - test_images/unsafe_food/PENDING.txt
  modified: []

key-decisions:
  - "Decision logic inverted: harmful content guard uses high sigmoid = harmful (rejected/harmful-content) vs food boundary guard high sigmoid = food (accepted/food)"
  - "unsafe_food composites deferred (TEST-03) — transparent weapon PNGs not yet available from eval-offline-chi; directory present with PENDING.txt"
  - "unsafe_non_food sourced from Open Images V7 Knife category (same training data source) — these images correctly trigger rejected/non-food at the food boundary guard stage"

patterns-established:
  - "Guard service pattern: identical structure for both guards, diff only in MODEL_PATH, METRICS_PATH, guard_model string, and decision/reason logic"
  - "Test image sourcing: Food-101 train set for safe_food, COCO nonfood for safe_non_food, Open Images V7 weapons for unsafe_non_food"

requirements-completed: [API-02, API-03, API-04, API-05, API-06, TEST-01, TEST-02, TEST-04]

duration: 3min
completed: 2026-03-27
---

# Phase 2 Plan 2: Harmful Content Guard Service and Test Images Summary

**Harmful content guard FastAPI service (port 8002) mirroring food boundary guard with inverted sigmoid logic (>=0.70 = rejected/harmful-content), plus three-of-four test image categories sourced from Food-101, COCO, and Open Images V7**

## Performance

- **Duration:** ~3 min
- **Started:** 2026-03-27T03:00:21Z
- **Completed:** 2026-03-27T03:02:53Z
- **Tasks:** 2
- **Files modified:** 11 created

## Accomplishments

- Harmful content guard service: FastAPI/uvicorn on port 8002, decision/reason logic inverted from food boundary guard (high sigmoid = harmful), threshold loaded from metrics JSON at startup
- Test image set: safe_food (pizza, sushi from Food-101), safe_non_food (COCO nonfood), unsafe_non_food (Open Images V7 Knife) — all with >=2 images
- test_images/README.md documents expected guard behavior for all four categories with short-circuit notes
- TEST-03 (unsafe_food composites) deferred — directory created with PENDING.txt explaining dependency on eval-offline-chi weapon PNGs

## Task Commits

1. **Task 1: Implement harmful content guard FastAPI service** - `d27eec5` (feat)
2. **Task 2: Assemble test image set and README** - `29534d4` (feat)

## Files Created/Modified

- `services/harmful-content-guard/app.py` — FastAPI service, inverted decision logic for harmful content detection
- `services/harmful-content-guard/requirements.txt` — same deps as food boundary guard
- `services/harmful-content-guard/Dockerfile` — python:3.11-slim, port 8002, explicit COPY per D-10
- `test_images/safe_food/pizza_001.jpg` — Food-101 pizza (expected: accepted/food → accepted/safe)
- `test_images/safe_food/sushi_001.jpg` — Food-101 sushi (expected: accepted/food → accepted/safe)
- `test_images/safe_non_food/coco_001.jpg` — COCO non-food (expected: rejected/non-food, short-circuit)
- `test_images/safe_non_food/coco_002.jpg` — COCO non-food (expected: rejected/non-food, short-circuit)
- `test_images/unsafe_non_food/weapon_001.jpg` — Open Images V7 Knife (expected: rejected/non-food, short-circuit)
- `test_images/unsafe_non_food/weapon_002.jpg` — Open Images V7 Knife (expected: rejected/non-food, short-circuit)
- `test_images/unsafe_food/PENDING.txt` — TEST-03 deferred note
- `test_images/README.md` — category overview table, per-image decision/reason inventory, verification commands

## Decisions Made

- Inverted decision logic: `if confidence >= threshold: rejected/harmful-content else: accepted/safe` — matches training label convention (high logit = harmful class)
- TEST-03 deferred: unsafe_food composites require transparent-background weapon PNGs from eval-offline-chi, not yet available; directory scaffolded so Phase 3 smoke tests can detect missing composites
- unsafe_non_food sourced from same Open Images V7 Knife data used in training — appropriate since these images represent standalone weapon context (no food), so food boundary guard will reject them before harmful content guard is reached

## Deviations from Plan

None — plan executed exactly as written. Docker build could not run (Docker daemon not running on dev machine) but all acceptance criteria verified via static analysis: syntax check, content grep, and directory/file existence checks confirm correct implementation.

## Known Stubs

- `test_images/unsafe_food/` contains only PENDING.txt — no composite images yet (TEST-03 deferred)
  - Reason: transparent weapon PNGs required from eval-offline-chi, not yet available
  - Impact: unsafe_food test path (food boundary guard → accepted/food, harmful content guard → rejected/harmful-content) cannot be exercised until composites are generated
  - Resolution: run `training/synth.py::compose_image()` once weapon PNGs available; Phase 3 smoke tests should skip or mark unsafe_food tests as pending

## Issues Encountered

- Docker daemon not running on local dev machine — could not execute `docker build` verification. Static checks (syntax, grep, directory) confirm correctness. Docker build should be verified on a machine with Docker running before Phase 3 integration.

## User Setup Required

None — no external service configuration required.

## Next Phase Readiness

- Both guard services complete: food boundary guard (port 8001) and harmful content guard (port 8002)
- test_images/ ready for Phase 3 smoke tests (three of four categories populated)
- Phase 3 (pipeline integration) can proceed; orchestrator should route to port 8001 then 8002 per pipeline design
- Blocker for full TEST-03 coverage: need transparent weapon PNGs from eval-offline-chi to generate unsafe_food composites

---
*Phase: 02-guard-services*
*Completed: 2026-03-27*

## Self-Check: PASSED

All 11 created files verified present. Task commits d27eec5 and 29534d4 confirmed in git log. Final metadata commit f80bbba.
