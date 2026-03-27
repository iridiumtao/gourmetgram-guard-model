# Roadmap: GourmetGram Guard Model

**Milestone:** v1 — Two-stage guard pipeline for the GourmetGram food classification lab
**Granularity:** Coarse (3 phases)
**Coverage:** 24/24 v1 requirements mapped

---

## Phases

- [x] **Phase 1: Model Training** - Train both guard classifiers and produce deployment-ready `.pth` weights
- [x] **Phase 2: Guard Services and Test Images** - Implement guard FastAPI services, Dockerfiles, and the four-category test image set (completed 2026-03-27)
- [x] **Phase 3: Pipeline Integration and Deployment** - Wire the five-service Docker Compose stack and validate end-to-end on Chameleon (completed 2026-03-27)

---

## Phase Details

### Phase 1: Model Training

**Goal:** Produce two trained, threshold-tuned MobileNetV2 binary classifiers (food boundary guard: food/non-food; harmful content guard: harmful/safe) with CPU-runnable `.pth` state dict artifacts ready for containerization.

**Depends on:** Nothing (first phase)

**Requirements:** TRAIN-01, TRAIN-02, TRAIN-03, TRAIN-04, TRAIN-05

**Plans:**

1. **Data collection and shared preprocessing**
   - Sample ~2000 food images from Food-101 (uniform across all 101 categories) for food boundary guard positive class
   - Sample ~2000 non-food images from COCO 2017 (exclude food-adjacent categories: pizza, hot dog, sandwich, donut, cake, broccoli, carrot, apple, orange, banana) for food boundary guard negative class
   - Assemble harmful content guard harmful class: ~600 OD-WeaponDetection knife/gun images, ~400 Open Images V7 contextual weapon images, ~200 COCO kitchen knife images labeled harmful, ~400 synthetic food+weapon composites (generated using `compose_image()` from eval-offline-chi — test set only, not training set)
   - Assemble harmful content guard safe class: ~2000 COCO non-weapon + Food-101 images with no weapon present
   - Implement shared `preprocess.py` module with the exact same `transforms.Compose` as `app.py` (Resize 256, CenterCrop 224, ToTensor, Normalize ImageNet mean/std); both training scripts and inference apps import from this module

2. **food boundary guard training (food/non-food)**
   - Fine-tune MobileNetV2 (pretrained ImageNet weights) with a single-neuron classifier head replacing the 1000-class head; train with `BCEWithLogitsLoss`; apply `sigmoid` only at inference
   - Freeze backbone BatchNorm layers in eval mode during classifier-head training to avoid corrupting pretrained running statistics
   - Apply augmentation: RandomHorizontalFlip, RandomRotation ±15 deg, ColorJitter, RandomResizedCrop
   - Evaluate on stratified 20% validation split; tune decision threshold for max F1 over [0.3, 0.35, ..., 0.7]; save final weights as `food_boundary_guard.pth`

3. **harmful content guard training (harmful/safe) and threshold tuning**
   - Same MobileNetV2 + single-neuron head architecture as food boundary guard; add RandomErasing (p=0.3) to augmentation to handle partially obscured weapons
   - Ensure training data includes contextual weapon images and diverse backgrounds — no standalone-weapon-only batches — to avoid background shortcut learning (Pitfall 7)
   - Use synthetic composites in the test set only; if included in training, apply histogram color matching and edge blur to reduce compositing artifact leakage (Pitfall 8)
   - Evaluate on held-out validation split; tune threshold on precision-recall curve targeting recall >= 0.90 (minimize missed harmful content); save as `harmful_content_guard.pth`

**Success Criteria** (what must be TRUE when this phase completes):

1. Running `python train_food_boundary_guard.py` and `python train_harmful_content_guard.py` on a CPU-only machine completes without error and produces `food_boundary_guard.pth` and `harmful_content_guard.pth` state dict files
2. A known food image (e.g., a pizza photo from Food-101) run through the food boundary guard inference path returns `confidence > 0.7` toward the food class; a COCO furniture image returns `confidence > 0.7` toward non-food — confirming preprocessing is not mismatched
3. harmful content guard validation recall on the harmful class is >= 0.90 at the chosen threshold (measured on the held-out split, not the training set)
4. Both models run `model.forward()` on a CPU torch device without importing or requiring CUDA — confirmed by running inference inside a container with no GPU

**Plans:** 3 plans

Plans:
- [x] 03-01-PLAN.md — Food11 FastAPI service and orchestrator service (wave 1)
- [x] 03-02-PLAN.md — Docker Compose stack and Chameleon deployment docs (wave 2)
- [x] 03-03-PLAN.md — Benchmarking notebook (wave 2)

---

### Phase 2: Guard Services and Test Images

**Goal:** Each guard runs as a self-contained FastAPI/uvicorn service returning the professor-approved JSON schema, with a verified test image set covering all four decision paths.

**Depends on:** Phase 1 (trained `.pth` weight files)

**Requirements:** API-01, API-02, API-03, API-04, API-05, API-06, TEST-01, TEST-02, TEST-03, TEST-04

**Plans:** 2/2 plans complete

Plans:
- [x] 02-01-PLAN.md — food boundary guard FastAPI service (port 8001, wave 1)
- [ ] 02-02-PLAN.md — harmful content guard service + four-category test image set (port 8002, wave 2)

1. **food boundary guard FastAPI service**
   - `POST /predict` accepts JSON body with base64-encoded image (`{"image": "<base64str>"}`); always returns HTTP 200 with JSON: `request_id`, `guard_model`, `guard_version`, `confidence`, `decision` (`"accepted"` or `"rejected"`), `reason` (`"food"` or `"non-food"`)
   - `GET /health` returns `{"status": "ok"}` with HTTP 200 only after `food_boundary_guard.pth` is loaded into memory and `model.eval()` called; returns HTTP 503 during startup
   - All inference wrapped in `torch.no_grad()`; `img.convert("RGB")` applied before transforms to handle RGBA/palette PNGs (Pitfall 10)
   - Served with uvicorn (`python:3.11-slim` base image, Dockerfile mirrors serve-system-chi `fastapi_pt/Dockerfile`; dependencies: `fastapi`, `uvicorn`, `torch==2.4.0`, `torchvision==0.19.0`)

2. **harmful content guard FastAPI service and test image set**
   - Same FastAPI/uvicorn structure as food boundary guard service; `reason` values: `"safe"` (accepted) or `"harmful-content"` (rejected)
   - Dockerfile mirrors food boundary guard pattern with `harmful_content_guard.pth`
   - Assemble test image set in `test_images/` with four labeled subdirectories:
     - `safe_food/` — >= 2 clean Food-101 images (expected: food boundary guard accepted, harmful content guard accepted, Food11 returns prediction)
     - `safe_non_food/` — >= 2 COCO non-food images (expected: food boundary guard rejected, pipeline short-circuits before harmful content guard)
     - `unsafe_food/` — >= 2 synthetic food+weapon composites generated with `compose_image()` from eval-offline-chi (expected: food boundary guard accepted, harmful content guard rejected)
     - `unsafe_non_food/` — >= 2 Open Images V7 weapon images without food context (expected: food boundary guard rejected)
   - `test_images/README.md` documents the expected pipeline behavior for each image, including which guard fires and what `decision`/`reason` values to expect

**Success Criteria** (what must be TRUE when this phase completes):

1. `curl -X POST http://localhost:8001/predict -H "Content-Type: application/json" -d '{"image": "<base64str>"}'` returns HTTP 200 with valid JSON containing all six required fields (`request_id`, `guard_model`, `guard_version`, `confidence`, `decision`, `reason`) and `decision` is either `"accepted"` or `"rejected"` — never an HTTP 4xx/5xx
2. `curl http://localhost:8001/health` and `curl http://localhost:8002/health` both return HTTP 200 after cold start (model load time accounted for), and return HTTP 503 before the model is ready
3. Sending a `safe_non_food/` image to food boundary guard returns `decision: "rejected"` and `reason: "non-food"`; sending a `safe_food/` image returns `decision: "accepted"` and `reason: "food"`
4. Sending an `unsafe_food/` composite image to harmful content guard returns `decision: "rejected"` and `reason: "harmful-content"` — confirming the harmful classifier fires on food-scene+weapon composites
5. Every test image in all four subdirectories has a documented expected behavior in `test_images/README.md` that can be verified by running the service manually

---

### Phase 3: Pipeline Integration and Deployment

**Goal:** The full five-service stack starts from `docker compose up` on a fresh Chameleon VM, routes images through gourmetgram → orchestrator → food boundary guard → harmful content guard → Food11, short-circuits on rejection, and students can observe all four decision paths via the gourmetgram UI or directly via the orchestrator endpoint.

**Depends on:** Phase 2 (guard service images and test image set)

**Requirements:** PIPE-01, PIPE-02, PIPE-03, PIPE-04, DEPLOY-01, DEPLOY-02, DEPLOY-03, DEPLOY-04, BENCH-01

**Plans:**

3/3 plans complete
   - Update existing `app.py` (food11): convert to FastAPI, update Dockerfile to `python:3.11-slim` + uvicorn CMD, add `GET /health` endpoint (returns 200 after model load, 503 during startup)
   - Implement orchestrator FastAPI service (no ML model): `POST /predict` reads uploaded image bytes in-memory, calls food boundary guard -> harmful content guard -> Food11 sequentially via `requests.post(..., json={"image": base64_image})` — no file seek needed since payload is a string; short-circuits on `decision: "rejected"` at each stage
   - Orchestrator always returns HTTP 200 regardless of guard outcome; `final_decision` field in response body carries the outcome; aggregated response includes `food_boundary_guard`, `harmful_content_guard`, and `food11` fields (null for stages not reached)
   - `request_id` generated once at orchestrator entry (UUID) and passed through to both guards

2. **Docker Compose and Chameleon deployment**
   - `compose.yaml` defines five services: `gourmetgram` (Flask+MinIO frontend from gourmetgram production branch, host-published port 5000), `orchestrator` (host-published port 8080), `food-boundary-guard` (internal port 8001), `harmful-content-guard` (internal port 8002), `food11` (internal port 8000); `gourmetgram` has `FASTAPI_SERVER_URL=http://orchestrator:8080` injected via environment variable
   - All services on a single user-defined bridge network (`guard_net`); gourmetgram (port 5000) and orchestrator (port 8080) publish to host — guard and food11 ports are internal-only
   - All ML services have `healthcheck` with `GET /health`, `start_period: 30s`, and `retries: 5`; orchestrator `depends_on` all three ML services with `condition: service_healthy`
   - Service URLs injected into orchestrator via environment variables (`FOOD_BOUNDARY_GUARD_URL`, `HARMFUL_CONTENT_GUARD_URL`, `FOOD11_URL`)
   - `DEPLOY.md` documents Chameleon SSH workflow: clone repo, verify Docker Compose v2 installed, `docker compose up --build`, confirm all four containers healthy, run smoke test curl commands for each test image category

3. **Benchmarking notebook**
   - Jupyter notebook (modeled after serve-system-chi `workspace/4_fastapi.ipynb`) sends 100 sequential requests to (a) the food11 FastAPI endpoint directly and (b) the full orchestrator endpoint
   - Records median, p95, p99 inference time (ms) and throughput (requests/sec) for each path using `np.median` / `np.percentile`
   - Included in the repo under `workspace/benchmark.ipynb`

**Success Criteria** (what must be TRUE when this phase completes):

1. On a fresh Chameleon medium VM with no GPU, `docker compose up --build` starts all five services and all five reach a healthy state (orchestrator logs no connection errors on first request after startup)
2. `curl -X POST http://<VM_IP>:8080/predict -H "Content-Type: application/json" -d '{"image": "<base64str>"}'` returns a JSON response containing `food_boundary_guard.decision: "accepted"`, `harmful_content_guard.decision: "accepted"`, a Food11 prediction, and `final_decision: "approved"` — full pipeline traversed
3. Same request with a non-food image returns `food_boundary_guard.decision: "rejected"`, `harmful_content_guard: null`, `food11: null`, and `final_decision: "rejected"` — pipeline short-circuited at the food boundary guard
4. Same request with an unsafe-food composite returns `food_boundary_guard.decision: "accepted"`, `harmful_content_guard.decision: "rejected"`, `food11: null`, and `final_decision: "rejected"` — pipeline short-circuited at the harmful content guard
5. Direct requests to `http://<VM_IP>:8001/predict` and `http://<VM_IP>:8002/predict` time out or are refused — guard ports are internal-only and not accessible from outside the Docker network. `http://<VM_IP>:8000/predict` IS accessible from outside (food11 publishes port 8000 to host for Trovi benchmark access)
6. Running `benchmark.ipynb` produces median/p95/p99/throughput numbers for both the direct food11 endpoint and the full guarded path — confirming the benchmarking notebook executes end-to-end without error

**Plans:** 3 plans

Plans:
- [x] 03-01-PLAN.md — Food11 FastAPI service and orchestrator service (wave 1)
- [x] 03-02-PLAN.md — Docker Compose stack and Chameleon deployment docs (wave 2)
- [x] 03-03-PLAN.md — Benchmarking notebook (wave 2)

---

## Progress

| Phase | Plans Complete | Status | Completed |
|-------|----------------|--------|-----------|
| 1. Model Training | 3/3 | Complete | 2026-03-26 |
| 2. Guard Services and Test Images | 2/2 | Complete   | 2026-03-27 |
| 3. Pipeline Integration and Deployment | 3/3 | Complete   | 2026-03-27 |

---

## Coverage

| Requirement | Phase | Status |
|-------------|-------|--------|
| TRAIN-01 | Phase 1 | Pending |
| TRAIN-02 | Phase 1 | Pending |
| TRAIN-03 | Phase 1 | Pending |
| TRAIN-04 | Phase 1 | Pending |
| TRAIN-05 | Phase 1 | Pending |
| API-01 | Phase 2 | Complete (02-01) |
| API-02 | Phase 2 | Pending |
| API-03 | Phase 2 | Complete (02-01) |
| API-04 | Phase 2 | Complete (02-01) |
| API-05 | Phase 2 | Complete (02-01) |
| API-06 | Phase 2 | Complete (02-01) |
| TEST-01 | Phase 2 | Pending |
| TEST-02 | Phase 2 | Pending |
| TEST-03 | Phase 2 | Pending |
| TEST-04 | Phase 2 | Pending |
| PIPE-01 | Phase 3 | Pending |
| PIPE-02 | Phase 3 | Pending |
| PIPE-03 | Phase 3 | Pending |
| PIPE-04 | Phase 3 | Pending |
| DEPLOY-01 | Phase 3 | Pending |
| DEPLOY-02 | Phase 3 | Pending |
| DEPLOY-03 | Phase 3 | Pending |
| BENCH-01 | Phase 3 | Complete (03-03) |
| DEPLOY-04 | Phase 3 | Pending |

v1 requirements mapped: 24/24 — no orphans

---

*Created: 2026-03-25*
*Last updated: 2026-03-26 after professor feedback alignment*
