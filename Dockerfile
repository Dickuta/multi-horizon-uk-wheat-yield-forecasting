FROM python:3.12-slim

# --- System dependencies required by some Python packages ---
# (prophet/statsmodels may need these; add more if your model tunning requires it)
RUN apt-get update && apt-get install -y --no-install-recommends \
    build-essential \
    gcc \
    && rm -rf /var/lib/apt/lists/*

WORKDIR /app

# Copy requirements first for layer caching
COPY requirements.txt pyproject.toml ./

# Install Python dependencies
# Using pip directly with requirements.txt for fastest layer caching
RUN pip install --no-cache-dir -U pip \
    && pip install --no-cache-dir -r requirements.txt

# Copy the rest of the application code
COPY . .

# ---------------------------------------------------------------------------
# Optional: install the package in editable mode so `import config` etc. works
# from anywhere inside the container.
# ---------------------------------------------------------------------------
RUN pip install --no-cache-dir -e ".[dev]"

# ---------------------------------------------------------------------------
# Create required data directories at build time (they'll be recreated at runtime
# too via config.ensure_dirs(), but having them present is nice).
# ---------------------------------------------------------------------------
RUN mkdir -p data/raw data/processed data/expected data/outputs

# ---------------------------------------------------------------------------
# Default command: run the leakage-free rerun script (matches the notebook's
# recommended path). Override this with `docker run ... python script_name.py`
# or `docker run ... jupyter notebook` if you prefer the UI.
# ---------------------------------------------------------------------------
CMD ["python", "scripts_run_initial_window_leakage_free.py"]

# ---------------------------------------------------------------------------
# Useful aliases you can also run at runtime:
#   docker run --rm <image> python scripts_make_fig2.py
#   docker run --rm -it <image> bash
# ---------------------------------------------------------------------------