# Stage 1: Build React + Vite frontend
FROM node:20-alpine AS frontend-builder
WORKDIR /build/frontend
COPY frontend/package.json frontend/package-lock.json* ./
RUN npm ci --no-audit --no-fund || npm install --no-audit --no-fund
COPY frontend/ ./
RUN npm run build

# Stage 2: Lightweight CPU-only Python runtime (FastAPI + DuckDB + ONNX Runtime)
FROM python:3.11-slim AS runtime
WORKDIR /app

ENV PYTHONDONTWRITEBYTECODE=1 \
    PYTHONUNBUFFERED=1 \
    APP_HOST=0.0.0.0 \
    APP_PORT=8002

COPY requirements.txt ./
RUN pip install --no-cache-dir -r requirements.txt

COPY app/ ./app/
COPY config/ ./config/
COPY scripts/ ./scripts/
COPY models/ ./models/
COPY reports/ ./reports/
COPY pytest.ini ./
COPY --from=frontend-builder /build/frontend/dist ./frontend/dist

# Ensure ONNX model & DuckDB seed exist inside container image
RUN if [ ! -f models/wafer_classifier.onnx ]; then python -m scripts.train_wafer_model; fi \
    && python -m scripts.seed_yms_db

EXPOSE 8002

HEALTHCHECK --interval=30s --timeout=5s --start-period=15s --retries=3 \
  CMD python -c "import json, os, sys, urllib.request; r = urllib.request.urlopen(f'http://127.0.0.1:{os.environ.get(\"APP_PORT\", \"8002\")}/health', timeout=3); d = json.loads(r.read().decode('utf-8')); r.close(); sys.exit(0 if getattr(r, 'status', 200) == 200 and isinstance(d, dict) and d.get('status') == 'ok' else 1)"

CMD ["sh", "-c", "if [ ! -f \"${DUCKDB_PATH:-data/yms_analytics.duckdb}\" ]; then python -m scripts.seed_yms_db; fi && exec uvicorn app.main:app --host \"${APP_HOST:-0.0.0.0}\" --port \"${APP_PORT:-8002}\""]
