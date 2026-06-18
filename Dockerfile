# syntax=docker/dockerfile:1

# =============================================================================
# Builder stage — compiles/installs Python dependencies into an isolated venv.
# Keeping this separate from the runtime stage means build tools (gcc, apt
# package lists, pip cache) never end up in the image that actually ships.
# =============================================================================
FROM python:3.12-slim AS builder

WORKDIR /build

# build-essential covers the rare case where a dependency has no prebuilt
# wheel for this platform/Python combination and needs to compile from source.
RUN apt-get update \
    && apt-get install -y --no-install-recommends build-essential \
    && rm -rf /var/lib/apt/lists/*

COPY requirements.txt .

RUN python -m venv /opt/venv
ENV PATH="/opt/venv/bin:${PATH}"

RUN pip install --no-cache-dir --upgrade pip \
    && pip install --no-cache-dir -r requirements.txt


# =============================================================================
# Runtime stage — minimal image that actually runs the API.
# =============================================================================
FROM python:3.12-slim AS runtime

# Shared libraries opencv-python and scikit-image's compiled extensions link
# against at import time. None of these pull in a GUI stack — they're just
# the .so files cv2 expects to find on a headless Linux host.
RUN apt-get update \
    && apt-get install -y --no-install-recommends \
        libgl1 \
        libglib2.0-0 \
        libsm6 \
        libxext6 \
        libxrender1 \
        libgomp1 \
    && rm -rf /var/lib/apt/lists/*

# Application processes never run as root.
RUN groupadd --gid 1000 appuser \
    && useradd --uid 1000 --gid appuser --create-home --shell /bin/bash appuser

WORKDIR /app

COPY --from=builder /opt/venv /opt/venv
ENV PATH="/opt/venv/bin:${PATH}" \
    PYTHONDONTWRITEBYTECODE=1 \
    PYTHONUNBUFFERED=1

# Only the two directories the API actually needs — never the training
# scripts, notebooks, raw data, or local .env file. Keeps the image small
# and avoids accidentally shipping anything sensitive.
COPY src/ ./src/
COPY models/ ./models/

RUN mkdir -p /app/uploads && chown -R appuser:appuser /app

USER appuser

EXPOSE 8000

# No curl in the final image on purpose — this avoids adding an extra
# package just for the healthcheck.
HEALTHCHECK --interval=30s --timeout=5s --start-period=15s --retries=3 \
    CMD ["python", "-c", "import urllib.request; urllib.request.urlopen('http://localhost:8000/health', timeout=3)"]

CMD ["uvicorn", "src.api.main:app", "--host", "0.0.0.0", "--port", "8000"]
