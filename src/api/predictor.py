"""Predictor service.

Route handlers in `main.py` stay thin: they hand the raw upload to this
module and translate the result (or exception) into an HTTP response.
Everything that touches the model, validates the image, or runs the
forensic pipeline lives here.
"""

from __future__ import annotations

import logging
from functools import lru_cache

import joblib
import numpy as np
from PIL import UnidentifiedImageError
from xgboost import XGBClassifier

from src.api import config
from src.features import feature_extractor
from src.preprocessing import image_preprocessor

log = logging.getLogger(__name__)


class PredictorError(Exception):
    """Base class for all predictor-service failures."""


class EmptyUploadError(PredictorError):
    """No file, or a zero-byte file, was uploaded."""


class InvalidImageError(PredictorError):
    """The uploaded bytes are not a recognisable image format."""


class ImageProcessingError(PredictorError):
    """The image format was recognised but the data could not be decoded."""


class PredictionExecutionError(PredictorError):
    """Something failed after the image was successfully decoded."""


@lru_cache(maxsize=1)
def get_model() -> XGBClassifier:
    """Load the trained XGBoost model once and reuse it for the process lifetime."""
    if not config.MODEL_PATH.exists():
        raise PredictionExecutionError(f"Model file not found: {config.MODEL_PATH}")
    log.info("Loading model from %s", config.MODEL_PATH)
    return joblib.load(config.MODEL_PATH)


def _require_non_empty(raw_bytes: bytes) -> bytes:
    if not raw_bytes:
        raise EmptyUploadError("No file uploaded.")
    return raw_bytes


def _decode_image(raw_bytes: bytes):
    """Open the upload with Pillow, mapping decode failures to domain errors."""
    try:
        return image_preprocessor.decode_image(raw_bytes)
    except UnidentifiedImageError as exc:
        raise InvalidImageError("Invalid image file.") from exc
    except OSError as exc:
        raise ImageProcessingError("Could not process image.") from exc


def _score(feature_vector: np.ndarray) -> tuple[str, float]:
    """Run predict_proba() and convert it into a (label, confidence) pair."""
    model = get_model()
    probabilities = model.predict_proba(feature_vector)[0]
    predicted_index = int(np.argmax(probabilities))
    label = config.CLASS_LABELS[predicted_index]
    confidence = float(probabilities[predicted_index])
    return label, confidence


def predict_from_bytes(raw_bytes: bytes) -> tuple[str, float]:
    """Run the full inference pipeline on raw upload bytes.

    Returns (prediction_label, confidence) on success. Raises a
    PredictorError subclass on failure — callers map that to an HTTP
    response; no stack trace ever reaches the client.
    """
    raw_bytes = _require_non_empty(raw_bytes)
    image = _decode_image(raw_bytes)

    try:
        rgb_array = image_preprocessor.preprocess_image(image)
        feature_vector = feature_extractor.build_feature_vector(rgb_array)
        return _score(feature_vector)
    except feature_extractor.FeatureValidationError as exc:
        # A pipeline contract was violated (wrong shape/NaN/inf). This is a
        # bug, not a user error, so we log the detail and respond generically.
        log.error("Feature validation failed: %s", exc)
        raise PredictionExecutionError("Prediction failed.") from exc
    except PredictorError:
        raise
    except Exception as exc:  # last line of defence — never leak internals
        log.exception("Unexpected failure during prediction")
        raise PredictionExecutionError("Prediction failed.") from exc


__all__ = [
    "PredictorError",
    "EmptyUploadError",
    "InvalidImageError",
    "ImageProcessingError",
    "PredictionExecutionError",
    "get_model",
    "predict_from_bytes",
]
