FROM python:3.11-slim

WORKDIR /app

# Install deps before copying source for layer cache efficiency
COPY services/harmful-content-guard/requirements.txt /app/requirements.txt
RUN pip install --no-cache-dir -r requirements.txt

# Copy only what this service needs — not the full repo root (per D-10)
COPY services/harmful-content-guard/app.py /app/app.py
COPY training/ /app/training/
COPY artifacts/weights/harmful_content_guard.pth /app/artifacts/weights/harmful_content_guard.pth
COPY artifacts/weights/harmful_content_guard_metrics.json /app/artifacts/weights/harmful_content_guard_metrics.json

EXPOSE 8002

# Build context must be repo root so training/ and artifacts/ resolve correctly
CMD ["uvicorn", "app:app", "--host", "0.0.0.0", "--port", "8002"]
