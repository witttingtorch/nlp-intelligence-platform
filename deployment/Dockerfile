# ============================================================
# NLP Intelligence Platform — Production Dockerfile
# ============================================================
# - Multi-stage build
# - Non-root runtime
# - Optimized for ML inference
# ============================================================

# ------------------------------------------------------------
# 1️⃣ Base image (shared)
# ------------------------------------------------------------
FROM python:3.11-slim AS base

ENV PYTHONDONTWRITEBYTECODE=1 \
    PYTHONUNBUFFERED=1 \
    PIP_NO_CACHE_DIR=1 \
    POETRY_VERSION=1.8.2 \
    APP_HOME=/app

WORKDIR $APP_HOME

# ------------------------------------------------------------
# 2️⃣ System dependencies
# ------------------------------------------------------------
FROM base AS system-deps

RUN apt-get update && apt-get install -y --no-install-recommends \
    build-essential \
    curl \
    ca-certificates \
    && rm -rf /var/lib/apt/lists/*

# ------------------------------------------------------------
# 3️⃣ Python dependencies (cached layer)
# ------------------------------------------------------------
FROM system-deps AS python-deps

# Copy only dependency files for better caching
COPY pyproject.toml ./

RUN pip install --upgrade pip \
    && pip install poetry==$POETRY_VERSION \
    && poetry config virtualenvs.create false \
    && poetry install --only main --no-root --no-interaction --no-ansi

# ------------------------------------------------------------
# 4️⃣ Application build
# ------------------------------------------------------------
FROM python-deps AS app-build

# Copy application code
COPY . .

# Sanity check: configs must exist
RUN test -f configs/base.yaml \
    && test -f configs/inference.yaml

# ------------------------------------------------------------
# 5️⃣ Runtime image (minimal & secure)
# ------------------------------------------------------------
FROM python:3.11-slim AS runtime

ENV PYTHONDONTWRITEBYTECODE=1 \
    PYTHONUNBUFFERED=1 \
    APP_HOME=/app

WORKDIR $APP_HOME

# Create non-root user
RUN addgroup --system appgroup \
    && adduser --system --ingroup appgroup appuser

# Copy installed Python packages
COPY --from=app-build /usr/local /usr/local

# Copy application code
COPY --from=app-build $APP_HOME $APP_HOME

# Set ownership
RUN chown -R appuser:appgroup $APP_HOME

USER appuser

# ------------------------------------------------------------
# 6️⃣ Runtime configuration
# ------------------------------------------------------------
EXPOSE 8000

HEALTHCHECK --interval=10s --timeout=2s --retries=5 \
  CMD curl -f http://localhost:8000/health || exit 1

# ------------------------------------------------------------
# 7️⃣ Entrypoint (Production-grade)
# ------------------------------------------------------------
CMD ["uvicorn", "inference.app:app", \
     "--host", "0.0.0.0", \
     "--port", "8000", \
     "--workers", "1"]
