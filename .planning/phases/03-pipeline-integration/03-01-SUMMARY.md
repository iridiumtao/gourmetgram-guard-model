---
phase: 03-pipeline-integration
plan: 01
subsystem: api
tags: [fastapi, uvicorn, mobilenetv2, pytorch, orchestrator, food11, docker]

# Dependency graph
requires:
  - phase: 02-guard-services
    provides: food-boundary-guard and harmful-content-guard FastAPI services with /predict and /health
provides:
  - services/food11/ — Food11 FastAPI service accepting base64 JSON, returning {prediction, probability}
  - services/orchestrator/ — Orchestrator chaining food-boundary-guard -> harmful-content-guard -> food11
affects:
  - 03-02 (docker-compose needs both services)
  - 03-03 (benchmarking notebook calls food11:8000 and orchestrator:8080)

# Tech tracking
tech-stack:
  added: [requests (orchestrator HTTP client)]
  patterns: [lifespan model loading, base64 image decode, sequential guard chain with short-circuit]

key-files:
  created:
    - services/food11/app.py
    - services/food11/requirements.txt
    - services/food11/Dockerfile
    - services/orchestrator/app.py
    - services/orchestrator/requirements.txt
    - services/orchestrator/Dockerfile
  modified: []

key-decisions:
  - "Food11 uses Dropout(0.5) classifier head matching food11.pth training architecture (guard services use 0.2)"
  - "Orchestrator returns HTTP 200 for all outcomes including errors — final_decision field carries routing status"
  - "Guard fields in orchestrator response are flat {decision, reason, confidence} subset per D-03, not full guard payload"
  - "Unreached guard stages return null per D-04 (short-circuit semantics visible in response)"

patterns-established:
  - "Sequential guard chain pattern: call guard -> check decision -> short-circuit or continue"
  - "Error handling pattern: catch downstream exception -> return {prediction: error, final_decision: error, error: str(e)}"
  - "Orchestrator stateless pattern: no ML model, no lifespan, /health always 200"

requirements-completed: [PIPE-02, PIPE-03]

# Metrics
duration: 2min
completed: 2026-03-27
---

# Phase 3 Plan 1: Pipeline Services Summary

**Food11 FastAPI service (MobileNetV2 11-class, port 8000) + orchestrator (sequential guard chain food-boundary -> harmful-content -> food11, short-circuit on rejection, port 8080)**

## Performance

- **Duration:** ~2 min
- **Started:** 2026-03-27T14:01:03Z
- **Completed:** 2026-03-27T14:02:44Z
- **Tasks:** 2
- **Files modified:** 6 created

## Accomplishments
- Food11 FastAPI service porting the existing Flask app: same MobileNetV2 architecture, INFERENCE_TRANSFORM, 11-class output matching gourmetgram contract {prediction, probability}
- Orchestrator service implementing sequential guard chain with short-circuit logic and null for unreached stages
- Both services satisfy DEPLOY-02 (CPU-only): map_location=cpu, torch==2.4.0, no CUDA deps

## Task Commits

Each task was committed atomically:

1. **Task 1: Create Food11 FastAPI service** - `c0d4390` (feat)
2. **Task 2: Create orchestrator service** - `066550b` (feat)

**Plan metadata:** (docs commit follows)

## Files Created/Modified
- `services/food11/app.py` - FastAPI service with lifespan model load, /health (503/200), /predict returning {prediction, probability}
- `services/food11/requirements.txt` - torch==2.4.0, torchvision==0.19.0, fastapi, uvicorn, pillow, numpy
- `services/food11/Dockerfile` - python:3.11-slim, port 8000, weights baked via COPY per D-15
- `services/orchestrator/app.py` - Stateless routing service: food-boundary-guard -> harmful-content-guard -> food11 with short-circuit
- `services/orchestrator/requirements.txt` - fastapi, uvicorn, requests (no torch)
- `services/orchestrator/Dockerfile` - python:3.11-slim, port 8080, no ML deps

## Decisions Made
- Food11 classifier uses Dropout(0.5) to match the food11.pth training architecture. Guard services use Dropout(0.2). This difference is intentional and documented in code comments.
- Orchestrator always returns HTTP 200 regardless of guard outcome or downstream error — final_decision field carries approved/rejected/error semantics, consistent with API-03 pattern (HTTP codes not for application logic).
- Error handling catches all exceptions from downstream calls and returns {final_decision: "error"} with the error string, keeping the orchestrator from surfacing 500s to gourmetgram.

## Deviations from Plan
None - plan executed exactly as written.

## Issues Encountered
None.

## User Setup Required
None - no external service configuration required.

## Next Phase Readiness
- Both services ready to be wired into docker-compose.yaml (Plan 03-02)
- Food11 port 8000 (internal + host-published for benchmark) and orchestrator port 8080 (host-published) align with D-12
- Benchmarking notebook (Plan 03-03) can target food11:8000 directly and orchestrator:8080 for comparison

---
*Phase: 03-pipeline-integration*
*Completed: 2026-03-27*
