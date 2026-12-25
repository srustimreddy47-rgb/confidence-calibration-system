# Single-image deployment: builds the React app, then serves it from FastAPI.
# One container, one port, no CORS. This is what Render / Fly / a HF Docker
# Space will run.

FROM node:22-slim AS web
WORKDIR /web
COPY web/package*.json ./
RUN npm ci
COPY web/ ./
RUN npm run build

FROM python:3.11-slim
WORKDIR /app

RUN apt-get update && apt-get install -y --no-install-recommends \
      build-essential \
    && rm -rf /var/lib/apt/lists/*

COPY requirements.txt requirements-api.txt ./
RUN pip install --no-cache-dir -r requirements-api.txt

COPY calibration_framework/ ./calibration_framework/
COPY api/ ./api/
COPY examples/ ./examples/
COPY pyproject.toml README.md LICENSE ./
RUN pip install --no-cache-dir -e . --no-deps

COPY --from=web /web/dist ./web/dist

ENV CALIB_DATA_DIR=/data \
    CALIB_DB_URL=sqlite:////data/calibration.db \
    PORT=8000
RUN mkdir -p /data

EXPOSE 8000
CMD ["sh", "-c", "uvicorn api.main:app --host 0.0.0.0 --port ${PORT:-8000}"]
