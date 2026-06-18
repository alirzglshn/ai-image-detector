"""Centralised configuration for the AI-image-detection API.

Every path, constant, and setting that the rest of the codebase needs is
defined here once, so nothing is hard-coded or duplicated in the route
handlers, the predictor service, or the feature/preprocessing modules.
"""

import os
from pathlib import Path


def _split_origins(raw: str) -> list[str]:
    """Turn a comma-separated env value into a clean list of origins."""
    return [origin.strip() for origin in raw.split(",") if origin.strip()]


# project root = three levels up from this file (src/api/config.py -> root)
BASE_DIR: Path = Path(__file__).resolve().parents[2]

MODELS_DIR: Path = BASE_DIR / "models"
MODEL_PATH: Path = MODELS_DIR / "xgboost.joblib"

UPLOAD_DIR: Path = BASE_DIR / "uploads"

# Image preprocessing — must stay in lock-step with the training pipeline.
TARGET_IMAGE_SIZE: int = 224

# The model was trained on exactly this many handcrafted forensic features,
# in exactly this order. Anything that produces a different count or order
# is a bug, not a runtime fluke, so callers should treat a mismatch as fatal.
EXPECTED_FEATURE_COUNT: int = 45

# Maximum upload size accepted by /predict (10 MB). Keeps a single malicious
# or accidental upload from exhausting memory during preprocessing.
MAX_UPLOAD_SIZE_BYTES: int = 10 * 1024 * 1024

# Class index -> human-readable label, matching the encoding used when the
# training labels were built (0 = real, 1 = ai). predict_proba() returns
# columns in this same order.
CLASS_LABELS: dict[int, str] = {0: "real", 1: "ai"}

# CORS — defaults to the local frontend. Override with a comma-separated
# CORS_ALLOWED_ORIGINS env var (e.g. in docker-compose) to support staging
# or production origins without rebuilding the image.
CORS_ALLOWED_ORIGINS: list[str] = _split_origins(
    os.environ.get("CORS_ALLOWED_ORIGINS", "http://localhost:3000")
)

LOG_LEVEL: str = os.environ.get("LOG_LEVEL", "INFO").upper()
