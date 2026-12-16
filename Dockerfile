# ---- Build stage ----
FROM python:3.12-slim AS builder

# System dependencies for prophet, xgboost, etc.
RUN apt-get update && apt-get install -y --no-install-recommends \
    build-essential \
    gcc \
    && rm -rf /var/lib/apt/lists/*

# Install uv
COPY --from=ghcr.io/astral-sh/uv:latest /uv /bin/uv

WORKDIR /app

# Copy dependency files first (layer caching)
COPY pyproject.toml ./

# Install dependencies into a virtual environment for clean layering
RUN uv venv /opt/venv && \
    uv pip install --no-cache -r pyproject.toml --python /opt/venv/bin/python

# Copy source and install package in editable mode
COPY . .
RUN uv pip install --no-cache -e ".[dev]" --python /opt/venv/bin/python


# ---- Runtime stage ----
FROM python:3.12-slim AS runtime

# Create non-root user
RUN groupadd -r appuser && useradd -r -g appuser -m -d /home/appuser -s /bin/bash appuser

# Copy virtual environment from builder
COPY --from=builder /opt/venv /opt/venv
ENV PATH="/opt/venv/bin:$PATH"

# Copy application code (as non-root)
WORKDIR /app
COPY --from=builder --chown=appuser:appuser /app .

# Create data directories
RUN mkdir -p data/raw data/processed data/expected data/outputs && \
    chown -R appuser:appuser /app/data

USER appuser

# Default command
CMD ["python", "run_leakage_free.py"]