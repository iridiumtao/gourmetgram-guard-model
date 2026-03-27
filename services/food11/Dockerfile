FROM python:3.11-slim

WORKDIR /app

# Install deps before copying source for layer cache efficiency
COPY services/food11/requirements.txt /app/requirements.txt
RUN pip install --no-cache-dir -r requirements.txt

# Copy only what this service needs — not the full repo root
COPY services/food11/app.py /app/app.py
COPY training/ /app/training/
COPY artifacts/weights/food11.pth /app/artifacts/weights/food11.pth

EXPOSE 8000

# Build context must be repo root so training/ and artifacts/ resolve correctly
CMD ["uvicorn", "app:app", "--host", "0.0.0.0", "--port", "8000"]
