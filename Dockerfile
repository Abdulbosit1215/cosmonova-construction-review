# syntax=docker/dockerfile:1
#
# COSMONOVA construction change review (Uzspace Challenge 2, New Tashkent)
#
# Targets:
#   serve     (default) web app on port 8000; reads cache/, outputs/ and the data pack
#   pipeline  same plus CPU PyTorch; runs backend.pipeline.run_pipeline to rebuild cache/ and outputs/
#
# The data pack, cache/ (about 1.1 GB) and weights/ are not in Git; mount them as volumes
# (see docker-compose.yml and the Docker section of README.md).

# ---- Frontend build ---------------------------------------------------------
FROM node:22-alpine AS frontend
WORKDIR /src/frontend
COPY frontend/package.json frontend/package-lock.json ./
RUN npm ci
COPY frontend/ ./
RUN npm run build

# ---- Shared Python base -----------------------------------------------------
FROM python:3.12-slim AS base
ENV PYTHONDONTWRITEBYTECODE=1 \
    PYTHONUNBUFFERED=1 \
    PIP_NO_CACHE_DIR=1 \
    PIP_DISABLE_PIP_VERSION_CHECK=1 \
    PYTHONPATH=/app \
    DATA_PACK_DIR=/data/pack \
    CACHE_DIR=/app/cache \
    WEIGHTS_DIR=/app/weights \
    OUTPUTS_DIR=/app/outputs
WORKDIR /app
# rasterio, pyogrio and pyproj ship manylinux wheels with GDAL/PROJ bundled; the rasterio wheel still needs libexpat1
RUN apt-get update && apt-get install -y --no-install-recommends libexpat1 && rm -rf /var/lib/apt/lists/*
COPY requirements.txt ./
RUN pip install -r requirements.txt
RUN useradd --create-home --uid 1000 app \
 && mkdir -p /app/cache /app/weights /app/outputs /data/pack \
 && chown -R app:app /app /data

# ---- Offline pipeline -------------------------------------------------------
FROM base AS pipeline
COPY requirements-pipeline.txt ./
RUN pip install --index-url https://download.pytorch.org/whl/cpu torch torchvision \
 && pip install -r requirements-pipeline.txt
COPY --chown=app:app pyproject.toml ./
COPY --chown=app:app backend/ backend/
COPY --chown=app:app audit/ audit/
COPY --chown=app:app outputs/ outputs/
COPY --chown=app:app tests/ tests/
COPY --chown=app:app tools/ tools/
COPY --from=frontend --chown=app:app /src/frontend/dist frontend/dist
USER app
CMD ["python", "-m", "backend.pipeline.run_pipeline"]

# ---- Web app (default target) -----------------------------------------------
FROM base AS serve
COPY --chown=app:app backend/ backend/
COPY --chown=app:app audit/ audit/
COPY --chown=app:app outputs/ outputs/
COPY --from=frontend --chown=app:app /src/frontend/dist frontend/dist
USER app
EXPOSE 8000
HEALTHCHECK --interval=30s --timeout=5s --start-period=60s --retries=3 \
  CMD python -c "import urllib.request; urllib.request.urlopen('http://127.0.0.1:8000/api/health', timeout=4)" || exit 1
CMD ["uvicorn", "backend.app:app", "--host", "0.0.0.0", "--port", "8000"]
