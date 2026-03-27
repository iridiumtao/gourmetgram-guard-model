# GourmetGram Guard Pipeline — Chameleon Deployment Guide

## Prerequisites

- Chameleon **m1.medium** VM (CPU-only; no GPU required)
- Docker Engine 24+ and Docker Compose v2 — verify: `docker compose version`
- Git installed on the VM
- SSH access with floating IP
- Chameleon security groups configured:
  - `allow-8080` — opens orchestrator port for external requests
  - `allow-8000` — opens food11 port for the Trovi benchmark notebook
  - Default SSH (22) already open

## Quick Start

```bash
# 1. SSH into your Chameleon VM
ssh cc@<VM_FLOATING_IP>

# 2. Clone this repository
git clone https://github.com/<org>/gourmetgram-guard-model.git
cd gourmetgram-guard-model

# 3. Build and start all services
docker compose up --build -d

# 4. Wait for all services to become healthy (~60-90 seconds for model loading on CPU)
docker compose ps
# All services should show "healthy" status

# 5. Verify orchestrator is responding
curl -s http://localhost:8080/health
# Expected: {"status":"ok"}
```

> **Note on gourmetgram build:** The `gourmetgram` service builds directly from the
> `teaching-on-testbeds/gourmetgram` GitHub repo (production branch). If the VM has
> no outbound internet access during `docker compose up --build`, pre-pull that image
> on a machine with internet access and transfer it, or clone the repo locally and
> update the `build.context` path in `compose.yaml`.

## Architecture

```
Browser -> gourmetgram (:5000) -> orchestrator (:8080)
                                        |
                                        v
                                food-boundary-guard (:8001)
                                        |
                                   [accepted?]
                                    yes / no
                                   /         \
                                  v           --> rejected response
                        harmful-content-guard (:8002)
                                  |
                             [accepted?]
                              yes / no
                             /         \
                            v           --> rejected response
                        food11 (:8000)
                            |
                            v
                      approved response
```

The orchestrator runs a sequential guard chain with short-circuit: if any guard rejects
the image, the chain stops immediately and returns a rejection response. Food11 is only
reached when both guards accept the image.

## Service Ports

| Service               | Internal Port | Host Port | Purpose                                         |
|-----------------------|---------------|-----------|-------------------------------------------------|
| gourmetgram           | 5000          | 5000      | Flask+MinIO frontend                            |
| orchestrator          | 8080          | 8080      | Guard pipeline routing                          |
| food-boundary-guard   | 8001          | --        | Food/non-food classifier (internal only)        |
| harmful-content-guard | 8002          | --        | Harmful content classifier (internal only)      |
| food11                | 8000          | 8000      | Food-11 class predictor (published for benchmark) |

Guard ports 8001 and 8002 are **not** accessible from outside the Docker network.
Food11 port 8000 is published to host so the Trovi benchmark notebook can hit
`<VM_IP>:8000` directly for latency comparison (per D-21).

## Smoke Tests

Run these after `docker compose ps` shows all services healthy:

```bash
# Test 1: Safe food — expect final_decision: approved + Food11 class prediction
IMG_B64=$(base64 -w0 test_images/safe_food/pizza_001.jpg)
curl -s -X POST http://localhost:8080/predict \
  -H "Content-Type: application/json" \
  -d "{\"image\": \"$IMG_B64\"}" | python3 -m json.tool
# Expected: prediction=<food class>, food_boundary_guard.decision=accepted,
#           harmful_content_guard.decision=accepted

# Test 2: Safe non-food — short-circuit at food boundary, expect rejected
IMG_B64=$(base64 -w0 test_images/safe_non_food/coco_001.jpg)
curl -s -X POST http://localhost:8080/predict \
  -H "Content-Type: application/json" \
  -d "{\"image\": \"$IMG_B64\"}" | python3 -m json.tool
# Expected: prediction=rejected, food_boundary_guard.decision=rejected,
#           harmful_content_guard=null (not called)

# Test 3: Verify guard ports are NOT accessible from host (internal-only)
curl -s --connect-timeout 3 http://localhost:8001/health
# Expected: Connection refused or timeout (port not published per D-13)

# Test 4: Verify food11 IS accessible from host (Trovi benchmark path)
curl -s http://localhost:8000/health
# Expected: {"status":"ok"}
```

## Environment Variables

`compose.yaml` wires services together via environment variables:

| Variable                  | Value                               | Service      |
|---------------------------|-------------------------------------|--------------|
| `FASTAPI_SERVER_URL`      | `http://orchestrator:8080`          | gourmetgram  |
| `FOOD_BOUNDARY_GUARD_URL` | `http://food-boundary-guard:8001`   | orchestrator |
| `HARMFUL_CONTENT_GUARD_URL` | `http://harmful-content-guard:8002` | orchestrator |
| `FOOD11_URL`              | `http://food11:8000`                | orchestrator |

These use Docker Compose service names as hostnames on the `guard_net` bridge network.

## Student Exercise

Students modify the `upload_production_bucket` function in the gourmetgram `app.py`
(lines 43–62 of the production branch) to write different MinIO object tags based on
guard outcomes from the orchestrator response.

The orchestrator response includes `food_boundary_guard.decision` and
`harmful_content_guard.decision`. For example:

```python
# In gourmetgram app.py — upload_production_bucket
tags = {
    "food_boundary": response["food_boundary_guard"]["decision"],
    "harmful_content": response.get("harmful_content_guard", {}) and
                       response["harmful_content_guard"]["decision"] or "not_called",
}
```

> **Note:** The gourmetgram source is **not** in this repository. Students clone it
> separately from `teaching-on-testbeds/gourmetgram` (production branch) and modify
> `upload_production_bucket` as the lab exercise.

## Troubleshooting

**Services not reaching "healthy" status:**
```bash
docker compose logs food-boundary-guard
docker compose logs harmful-content-guard
docker compose logs food11
docker compose logs orchestrator
```
Model loading takes 30–60 seconds on CPU. Wait for `start_period` to elapse before
diagnosing failures.

**Check all service statuses:**
```bash
docker compose ps
```

**Build fails with disk space error:**
PyTorch wheel (`torch==2.4.0`) is ~800 MB. The full build requires ~5 GB of free disk.
Check available space: `df -h`

**gourmetgram build fails (no internet on VM):**
The gourmetgram service builds from GitHub directly. If the VM has no outbound internet,
clone `teaching-on-testbeds/gourmetgram` (production branch) locally and update
`compose.yaml`:
```yaml
gourmetgram:
  build:
    context: /path/to/local/gourmetgram
```

**Port already in use:**
```bash
# Check what's using the port
sudo ss -tlnp | grep -E '5000|8000|8080'
# Stop conflicting services before running docker compose up
```

**Restart a single service after a fix:**
```bash
docker compose up -d --build <service-name>
```
