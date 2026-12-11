# CPU-only image for the FastAPI service.
# Build from the repository root:  docker build -f api/Dockerfile -t exoplanet-classifier-api .
FROM python:3.11-slim AS runtime

ENV PYTHONDONTWRITEBYTECODE=1 \
    PYTHONUNBUFFERED=1 \
    PIP_NO_CACHE_DIR=1 \
    OMP_NUM_THREADS=2 \
    MPLCONFIGDIR=/tmp/matplotlib

WORKDIR /app

# libgomp1 is required by the XGBoost wheel; curl backs the healthcheck.
RUN apt-get update \
    && apt-get install -y --no-install-recommends libgomp1 curl \
    && rm -rf /var/lib/apt/lists/*

# Optional: point pip at the CPU-only PyTorch wheel index to keep the image small.
ARG TORCH_INDEX_URL=""
COPY requirements.txt ./
RUN if [ -n "$TORCH_INDEX_URL" ]; then \
        pip install --extra-index-url "$TORCH_INDEX_URL" -r requirements.txt; \
    else \
        pip install -r requirements.txt; \
    fi

COPY src ./src
COPY api ./api

# Models and cached light curves are mounted at runtime (see docker-compose.yml).
RUN mkdir -p models data/lightcurves data/processed

RUN useradd --create-home --uid 10001 appuser \
    && chown -R appuser:appuser /app
USER appuser

EXPOSE 8000

HEALTHCHECK --interval=30s --timeout=5s --start-period=40s --retries=3 \
    CMD curl -fsS http://127.0.0.1:8000/health || exit 1

CMD ["uvicorn", "api.main:app", "--host", "0.0.0.0", "--port", "8000", "--workers", "1"]
