FROM python:3.11-slim

WORKDIR /app

# Install deps before copying source for layer cache efficiency
COPY services/orchestrator/requirements.txt /app/requirements.txt
RUN pip install --no-cache-dir -r requirements.txt

# Orchestrator is pure routing — no ML model, no training/, no artifacts/
COPY services/orchestrator/app.py /app/app.py

EXPOSE 8080

# Build context must be repo root (same pattern as other services)
CMD ["uvicorn", "app:app", "--host", "0.0.0.0", "--port", "8080"]
