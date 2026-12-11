FROM python:3.11-slim

WORKDIR /app

# System dependencies for OpenCV & Pillow
RUN apt-get update && apt-get install -y --no-install-recommends \
    libgl1 \
    libglib2.0-0 \
    && rm -rf /var/lib/apt/lists/*

COPY requirements.txt .
RUN pip install --no-cache-dir -r requirements.txt

# Copy backend, configs, prebuilt React UI (web/dist), outputs & data
COPY configs ./configs
COPY src ./src
COPY outputs ./outputs
COPY web/dist ./web/dist
COPY data ./data

# Hugging Face Spaces runs on port 7860
EXPOSE 7860

CMD ["uvicorn", "src.api.server:app", "--host", "0.0.0.0", "--port", "7860"]
